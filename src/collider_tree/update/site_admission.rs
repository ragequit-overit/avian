//! Site-local lifecycle storage shared by the public plugin and observer tests.
pub mod api;
use api::SiteError;
pub(in crate::collider_tree) mod maintenance;
pub(crate) mod routing;
use super::*;
use ColliderTreeProxyFlags as Flags;
use ColliderTreeProxyKey as Key;
use ColliderTreeType as Kind;

#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
#[component(immutable)]
/// Opaque, world-local occupancy. Insert in the creating bundle of each direct participant.
pub struct Site {
    world: Option<bevy::ecs::world::WorldId>,
    root: Entity,
    generation: u64,
}

#[derive(Component)]
#[component(immutable)]
/// One explicit hop from a collider or caster to its directly bound body.
pub struct OwnedBy(pub Entity);

#[derive(Default)]
struct Space {
    published: bool,
    id: Option<Site>,
    trees: ColliderTrees,
    moves: MovedProxies,
    scratch: EnlargedProxies,
    retry: bool,
    inputs: [maintenance::Input; 4],
    #[cfg(test)]
    visits: core::sync::atomic::AtomicUsize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Admission {
    site: Site,
    owner: Entity,
    collider: Entity,
    key: Key,
}

#[derive(Resource, Default)]
pub(crate) struct Sites {
    world: Option<bevy::ecs::world::WorldId>,
    installed: bool,
    validated: bool,
    error: Option<SiteError>,
    // Index of retained admissions by owner. No reverse scan on insertion or casting.
    owners: HashMap<Entity, (Site, usize)>,
    #[cfg(test)]
    limit: Option<usize>,
    #[cfg(test)]
    sibling_visits: usize,
    awaiting_refit: bool,
    spaces: [Space; 2],
    generation: u64,
    live: HashMap<Entity, Admission>,
    #[cfg(test)]
    writes: Vec<Admission>,
    #[cfg(test)]
    metadata_writes: usize,
    #[cfg(test)]
    refusals: Vec<Entity>,
}

// The lifetime of a body binding follows its ECS entity, including disabled
// and colliderless bodies. Refused entities cannot grow a routing table.
#[derive(Component, Default)]
pub(crate) struct BodySite(Option<Site>);

type Bindings<'w, 's> = Query<
    'w,
    's,
    (
        Option<&'static Site>,
        Option<&'static OwnedBy>,
        Option<&'static ColliderOf>,
        Has<RigidBody>,
        Option<&'static BodySite>,
    ),
    Allow<Disabled>,
>;

fn resolve(
    bindings: &Bindings,
    collider: Entity,
    key: Key,
    membership: Membership<'_>,
) -> Option<Admission> {
    let (site, owner, attachment, is_body, retained) = bindings.get(collider).ok()?;
    let is_body = is_body && membership.retains::<RigidBody>(collider);
    let attachment = membership.surviving(collider, attachment);
    let (site, owner, retained) = match (
        membership.surviving(collider, site),
        membership.surviving(collider, owner),
    ) {
        (Some(site), None) => (*site, collider, retained),
        (None, Some(&OwnedBy(owner))) if !is_body => {
            let (site, indirect, _, is_owner_body, retained) = bindings.get(owner).ok()?;
            let (Some(site), None) = (
                membership.surviving(owner, site),
                membership.surviving(owner, indirect),
            ) else {
                return None;
            };
            let is_owner_body = is_owner_body && membership.retains::<RigidBody>(owner);
            // Removing RigidBody detaches already admitted colliders. Their
            // independent participant still authorizes the standalone proxy.
            if !is_owner_body && key == Key::PLACEHOLDER {
                return None;
            }
            (*site, owner, retained)
        }
        _ => return None,
    };
    if retained.and_then(|b| b.0).is_some_and(|id| id != site)
        || !bindings.contains(site.root)
        || attachment.is_some_and(|a| a.body != owner)
    {
        return None;
    }
    Some(Admission {
        site,
        owner,
        collider,
        key,
    })
}

impl Sites {
    // A retag does not move the owner's existing self or child proxies.
    fn owner_agrees(&self, request: &Admission) -> bool {
        self.owners
            .get(&request.owner)
            .is_none_or(|(site, _)| *site == request.site)
    }

    fn limit(&self) -> usize {
        #[cfg(test)]
        if let Some(n) = self.limit {
            return n;
        }
        maintenance::CAPACITY
    }

    fn refuse(&mut self, entity: Entity) {
        #[cfg(test)]
        self.refusals.push(entity);
        self.error = Some(SiteError::Binding(entity));
    }

    fn occupy(&mut self, index: usize, root: Entity) -> Site {
        let space = &mut self.spaces[index];
        assert!(space.trees.iter_trees().all(|t| t.proxies.is_empty()));
        self.generation = self.generation.checked_add(1).unwrap();
        let site = Site {
            world: self.world,
            root,
            generation: self.generation,
        };
        *space = Space {
            id: Some(site),
            ..default()
        };
        site
    }

    // No fallback by numeric key or by root alone. Validate the retained
    // admission and the actual slot before giving either index to a writer.
    fn validate(
        &mut self,
        entity: Entity,
        request: Option<Admission>,
    ) -> Option<(usize, Admission)> {
        if let Some(a) = request
            && let Some(i) = self.spaces.iter().position(|s| s.id == Some(a.site))
            && a.collider == entity
            && if a.key == Key::PLACEHOLDER {
                !self.live.contains_key(&entity)
            } else {
                self.live.get(&entity) == Some(&a)
                    && self.spaces[i]
                        .trees
                        .get_proxy(a.key)
                        .is_some_and(|p| p.collider == entity)
            }
        {
            return Some((i, a));
        }
        if request.is_some_and(|a| !self.owns(a.site)) {
            #[cfg(test)]
            self.refusals.push(entity);
        } else {
            self.refuse(entity);
        }
        None
    }

    fn writer(
        &mut self,
        entity: Entity,
        request: Option<Admission>,
    ) -> Option<Writer<'_, impl FnMut(Key, &ColliderTrees, &MovedProxies)>> {
        let (i, mut admission) = self.validate(entity, request)?;
        let space = &mut self.spaces[i];
        let live = &mut self.live;
        let owners = &mut self.owners;
        #[cfg(test)]
        let writes = &mut self.writes;
        let inputs = &mut space.inputs;
        Some(Writer {
            trees: &mut space.trees,
            moves: &mut space.moves,
            record: move |key, _trees: &ColliderTrees, _moves: &MovedProxies| {
                #[cfg(test)]
                let (trees, moves) = (_trees, _moves);
                let old = admission.key;
                admission.key = key;
                let changed = if key == Key::PLACEHOLDER { old } else { key };
                let input = &mut inputs[changed.tree_type() as usize];
                input.invalidate();
                if key == Key::PLACEHOLDER {
                    input.dirty.remove(old.id());
                }
                if key == Key::PLACEHOLDER {
                    live.remove(&entity).unwrap();
                    let entry = owners.get_mut(&admission.owner).unwrap();
                    entry.1 -= 1;
                    if entry.1 == 0 {
                        owners.remove(&admission.owner);
                    }
                } else if live.insert(entity, admission).is_none() {
                    owners
                        .entry(admission.owner)
                        .or_insert((admission.site, 0))
                        .1 += 1;
                }
                #[cfg(test)]
                if key == Key::PLACEHOLDER {
                    assert!(trees.get_proxy(old).is_none());
                    assert!(!moves.contains(old));
                    assert!(
                        !trees
                            .tree_for_type(old.tree_type())
                            .moved_proxies
                            .contains(&old.id())
                    );
                } else {
                    assert_eq!(trees.get_proxy(key).unwrap().collider, entity);
                    assert!(moves.contains(key));
                    assert!(
                        trees
                            .tree_for_type(key.tree_type())
                            .moved_proxies
                            .contains(&key.id())
                    );
                }
                #[cfg(test)]
                writes.push(admission);
            },
        })
    }
}

impl Storage for Sites {
    type Trees = (
        ResMut<'static, Sites>,
        Bindings<'static, 'static>,
        Query<'static, 'static, (&'static RigidBodyColliders, &'static RigidBody), Allow<Disabled>>,
    );
    type Moves = ();

    fn can_publish(
        (sites, bindings, _): &mut SystemParamItem<Self::Trees>,
        entity: Entity,
        key: Key,
        kind: Kind,
        membership: Membership,
    ) -> bool {
        if (key == Key::PLACEHOLDER || key.tree_type() != kind)
            && let Some(a) = resolve(bindings, entity, key, membership)
            && let Some(space) = sites.spaces.iter().find(|s| s.id == Some(a.site))
            && space.trees.tree_for_type(kind).proxies.next_push_index() >= sites.limit()
        {
            sites.error = Some(SiteError::Capacity(entity));
            return false;
        }
        true
    }

    fn validate_insertion(
        trees: &mut SystemParamItem<Self::Trees>,
        collider: Entity,
        inserts_shape: impl FnOnce() -> bool,
        key_for: impl Fn(Entity) -> Option<Key>,
    ) -> bool {
        let Ok((_, _, Some(attachment), _, _)) = trees.1.get(collider) else {
            return true;
        };
        let body = attachment.body;
        let Ok((colliders, rb)) = trees.2.get_inner(body) else {
            return true;
        };
        let existing = trees.0.live.get(&collider);
        if body != collider && existing.is_none_or(|a| a.key.is_standalone()) {
            return true;
        }
        if let Some(a) = existing
            && a.owner == body
            && !a.key.is_standalone()
        {
            // A duplicate attachment cannot migrate a current child. The
            // per-child publish still checks its binding and native slot.
            if a.key.tree_type() == Kind::from_body(Some(*rb)) {
                return true;
            }
            // After a refused body migration the hierarchy still queues a
            // ColliderOf refresh for every descendant. These must neither
            // repeat the whole list walk nor retry one child in isolation.
            // Explicit shape edits can precede the body observer or retry it.
            if !inserts_shape() {
                return false;
            }
        }
        Self::validate_body(trees, body, colliders, Membership::Current, key_for)
    }

    fn select<'a>(
        (sites, bindings, _): &'a mut SystemParamItem<Self::Trees>,
        _: &'a mut SystemParamItem<Self::Moves>,
        collider: Entity,
        key: Key,
        replacement: Change<'_>,
    ) -> Option<Writer<'a, impl FnMut(Key, &ColliderTrees, &MovedProxies)>> {
        let request = match replacement {
            Change::Publish(body, membership) => resolve(bindings, collider, key, membership)
                .filter(|a| {
                    body.is_none_or(|body| {
                        body == a.owner
                            && membership.retains::<RigidBody>(body)
                            && matches!(bindings.get(body), Ok((_, _, _, true, _)))
                    }) && sites.owner_agrees(a)
                }),
            Change::Withdraw => sites.live.get(&collider).copied().filter(|a| a.key == key),
        };
        sites.writer(collider, request)
    }

    fn validate_body(
        trees: &mut SystemParamItem<Self::Trees>,
        body: Entity,
        colliders: &RigidBodyColliders,
        membership: Membership<'_>,
        key_for: impl Fn(Entity) -> Option<Key>,
    ) -> bool {
        // Discard can see a replaced Site in both archetypes, but only its
        // old value is readable. It cannot authorize the pending flag edit.
        if let Membership::Transition {
            entity,
            components,
            discarded,
            ..
        } = membership
            && entity == body
            && components
                .valid_component_id::<Site>()
                .is_some_and(|id| discarded.contains(&id))
        {
            trees.0.refuse(body);
            return false;
        }
        // Reserve enough free IDs for every sibling before the first
        // migration. StableVec fills holes before growing its backing table.
        let destination = trees
            .2
            .get(body)
            .ok()
            .map(|(_, rb)| Kind::from_body(Some(*rb)));
        let mut required = 0;
        for collider in colliders.iter() {
            #[cfg(test)]
            {
                trees.0.sibling_visits += 1;
            }
            if !membership.edits_existing::<Collider>(collider) {
                continue;
            }
            let key = key_for(collider).unwrap_or(Key::PLACEHOLDER);
            if key == Key::PLACEHOLDER && !trees.0.live.contains_key(&collider) {
                continue;
            }
            if destination.is_some_and(|kind| kind != key.tree_type()) {
                required += 1;
            }
            // Selection performs all admission and slot checks. Dropping
            // this writer without publishing leaves both indexes untouched.
            if Self::select(
                trees,
                &mut (),
                collider,
                key,
                Change::Publish(Some(body), membership),
            )
            .is_none()
            {
                trees.0.refuse(body);
                return false;
            }
        }
        if required > 0
            && let Some(kind) = destination
            && let Some((id, _)) = trees.0.owners.get(&body)
            && let Some(space) = trees.0.spaces.iter().find(|s| s.id == Some(*id))
            && space.trees.tree_for_type(kind).proxies.len() + required > trees.0.limit()
        {
            trees.0.error = Some(SiteError::Capacity(body));
            return false;
        }
        true
    }

    fn proxy_mut<'a>(
        (sites, bindings, _): &'a mut SystemParamItem<Self::Trees>,
        collider: Entity,
        key: Key,
        membership: Membership<'_>,
    ) -> Option<&'a mut ColliderTreeProxy> {
        if key == Key::PLACEHOLDER {
            return None;
        }
        let (i, _) = sites.validate(collider, resolve(bindings, collider, key, membership))?;
        #[cfg(test)]
        {
            sites.metadata_writes += 1;
        }
        sites.spaces[i].inputs[key.tree_type() as usize].invalidate();
        sites.spaces[i].trees.get_proxy_mut(key)
    }
}

#[cfg(test)]
fn setup() -> (App, [Site; 2]) {
    let mut app = App::new();
    app.init_schedule(PhysicsSchedule)
        .init_schedule(SubstepSchedule)
        .add_plugins((
            ColliderHierarchyPlugin,
            ColliderBackendPlugin::<Collider>::default(),
        ))
        .init_resource::<Sites>()
        .register_required_components_with::<Collider, Key>(|| Key::PLACEHOLDER);
    ColliderTreeUpdatePlugin::<Collider>::register_observers::<Sites>(&mut app);
    // Tag-only edits do not trigger any of the native collider observers.
    app.add_observer(
        |event: On<Insert<(Site, OwnedBy)>>, bindings: Bindings, mut sites: ResMut<Sites>| {
            if sites.live.values().any(|a| {
                (a.collider == event.entity || a.owner == event.entity)
                    && resolve(&bindings, a.collider, a.key, Membership::Current) != Some(*a)
            }) {
                sites.refusals.push(event.entity);
            }
        },
    );
    let world = app.world_mut();
    let ids = [0, 1].map(|index| {
        let root = world.spawn_empty().id();
        world.resource_mut::<Sites>().occupy(index, root)
    });
    (app, ids)
}

#[cfg(test)]
fn shape() -> Collider {
    Collider::capsule(0.5, 2.0)
}

#[cfg(test)]
fn key(world: &World, entity: Entity) -> Key {
    *world.get::<Key>(entity).unwrap()
}

#[cfg(test)]
fn spawn(world: &mut World, bundle: impl Bundle) -> Entity {
    let entity = world.commands().spawn((Transform::default(), bundle)).id();
    world.flush();
    entity
}

#[cfg(test)]
fn check(
    world: &World,
    site: Site,
    collider: Entity,
    kind: Kind,
    body: Option<Entity>,
) -> &ColliderTreeProxy {
    let sites = world.resource::<Sites>();
    let key = key(world, collider);
    assert_ne!(key, Key::PLACEHOLDER);
    assert_eq!(key.tree_type(), kind);
    let space = sites.spaces.iter().find(|s| s.id == Some(site)).unwrap();
    let tree = space.trees.tree_for_type(kind);
    let proxy = space.trees.get_proxy(key).unwrap();
    assert_eq!((proxy.collider, proxy.body), (collider, body));
    assert_eq!(sites.live[&collider].site, site);
    assert_eq!(
        sites
            .spaces
            .iter()
            .flat_map(|s| s.trees.iter_trees())
            .flat_map(|t| t.proxies.iter())
            .filter(|(_, p)| p.collider == collider)
            .count(),
        1
    );
    let aabb = Aabb::from(world.get::<EnlargedAabb>(collider).unwrap().get());
    assert_eq!(tree.get_proxy_aabb(key.id()), Some(aabb));
    let mut hits = Vec::new();
    tree.aabb_traverse(aabb, |id| {
        hits.push(tree.get_proxy(id).unwrap().collider);
        true
    });
    assert!(hits.contains(&collider));
    assert!(space.moves.contains(key));
    assert!(tree.moved_proxies.contains(&key.id()));
    proxy
}

#[test]
fn site_admission_equal_keys() {
    for reverse in [false, true] {
        let (mut app, [a, b]) = setup();
        let world = app.world_mut();
        for (i, space) in world.resource_mut::<Sites>().spaces.iter_mut().enumerate() {
            space.scratch.dynamic_proxies.global.set_and_grow(i);
        }
        let [first, second] = if reverse { [b, a] } else { [a, b] }
            .map(|site| spawn(world, (site, RigidBody::Dynamic, shape())));
        let [left, right] = if reverse {
            [second, first]
        } else {
            [first, second]
        };
        let zero = Key::new(ProxyId::new(0), Kind::Dynamic);
        for (entity, site) in [(left, a), (right, b)] {
            assert_eq!(key(world, entity), zero);
            check(world, site, entity, Kind::Dynamic, Some(entity));
            assert!(
                world
                    .resource::<Sites>()
                    .writes
                    .iter()
                    .filter(|w| w.collider == entity)
                    .all(|w| w.site == site && w.key == zero)
            );
        }
        world.commands().entity(left).remove::<Collider>();
        world.flush();
        assert_eq!(key(world, left), Key::PLACEHOLDER);
        check(world, b, right, Kind::Dynamic, Some(right));
        let sites = world.resource::<Sites>();
        assert!(sites.refusals.is_empty());
        assert!(sites.spaces[0].moves.proxies().is_empty());
        assert!(sites.spaces[0].trees.dynamic_tree.moved_proxies.is_empty());
        assert_eq!(sites.spaces[1].moves.proxies(), &[zero]);
        assert_eq!(
            &*sites.spaces[1].trees.dynamic_tree.moved_proxies,
            &[zero.id()]
        );
        for (i, space) in sites.spaces.iter().enumerate() {
            let bits = &space.scratch.dynamic_proxies.global;
            assert!(bits.get(i));
            assert!(!bits.get(1 - i));
        }
    }
}

#[test]
fn site_admission_child_and_migration() {
    let (mut app, [a, b]) = setup();
    let world = app.world_mut();
    let owner = spawn(world, (a, RigidBody::Dynamic));
    // Staging ancestry has a different site and no rigid body.
    let staging = spawn(world, b);
    let child = spawn(
        world,
        (
            ChildOf(staging),
            OwnedBy(owner),
            shape(),
            Sensor,
            CollisionEventsEnabled,
        ),
    );
    let flags = Flags::SENSOR | Flags::CONTACT_EVENTS;
    assert_eq!(check(world, a, child, Kind::Standalone, None).flags, flags);
    world
        .commands()
        .entity(child)
        .insert(ColliderOf { body: owner });
    world.flush();
    assert_eq!(
        check(world, a, child, Kind::Dynamic, Some(owner)).flags,
        flags
    );
    world.entity_mut(owner).insert(RigidBody::Kinematic);
    assert_eq!(
        check(world, a, child, Kind::Kinematic, Some(owner)).flags,
        flags
    );
    world.entity_mut(child).remove::<ColliderOf>();
    assert_eq!(check(world, a, child, Kind::Standalone, None).flags, flags);
    world.entity_mut(child).insert(ColliderOf { body: owner });
    world.entity_mut(owner).remove::<Site>();
    world
        .commands()
        .entity(child)
        .remove::<(OwnedBy, Collider)>();
    world.flush();
    assert_eq!(key(world, child), Key::PLACEHOLDER);
    let sites = world.resource::<Sites>();
    assert!(sites.live.is_empty());
    assert!(sites.refusals.is_empty());
    assert!(
        sites
            .writes
            .iter()
            .all(|w| w.site == a && w.owner == owner && w.collider == child)
    );
    assert!(sites.spaces.iter().all(|s| s.moves.proxies().is_empty()));

    // Native hierarchy emits its own deferred attachment in the same flush.
    world.entity_mut(owner).insert(a);
    let native = spawn(world, (OwnedBy(owner), ChildOf(owner), shape()));
    check(world, a, native, Kind::Kinematic, Some(owner));
    let sites = world.resource::<Sites>();
    let mut writes = sites.writes.iter().filter(|w| w.collider == native);
    let first = writes.next().unwrap();
    assert_eq!((first.site, first.key.tree_type()), (a, Kind::Standalone));
    assert_eq!(writes.next().unwrap().key, Key::PLACEHOLDER);
    assert!(sites.writes.iter().all(|w| w.site == a && w.owner == owner));
    assert!(sites.refusals.is_empty());
    world.entity_mut(owner).remove::<RigidBody>();
    check(world, a, native, Kind::Standalone, None);
    assert!(world.resource::<Sites>().refusals.is_empty());
}

#[test]
fn site_admission_disable_and_reenable() {
    let (mut app, [a, b]) = setup();
    let world = app.world_mut();
    let other = spawn(world, (b, shape()));
    for disabled_entity in [false, true] {
        let e = spawn(world, (a, shape(), Sensor));
        for despawn in [false, true] {
            if disabled_entity {
                world.entity_mut(e).insert(Disabled);
            } else {
                world.entity_mut(e).insert(ColliderDisabled);
            }
            assert_eq!(key(world, e), Key::PLACEHOLDER);
            assert!(!world.resource::<Sites>().live.contains_key(&e));
            let writes = world.resource::<Sites>().writes.len();
            if despawn {
                world.commands().entity(e).despawn();
            } else if disabled_entity {
                world.commands().entity(e).remove::<Disabled>();
            } else {
                world.commands().entity(e).remove::<ColliderDisabled>();
            }
            world.flush();
            if despawn {
                let sites = world.resource::<Sites>();
                assert_eq!(sites.writes.len(), writes);
                assert!(sites.spaces[0].trees.standalone_tree.proxies.is_empty());
                assert!(sites.spaces[0].moves.proxies().is_empty());
                assert!(!sites.live.contains_key(&e));
            } else {
                assert_eq!(
                    check(world, a, e, Kind::Standalone, None).flags,
                    Flags::SENSOR
                );
            }
            assert_eq!(
                check(world, b, other, Kind::Standalone, None).flags,
                Flags::empty()
            );
        }
    }
    assert!(world.resource::<Sites>().refusals.is_empty());
}

#[test]
fn site_admission_static_resize_and_flags() {
    let (mut app, [a, b]) = setup();
    let world = app.world_mut();
    let survivor = spawn(world, (b, RigidBody::Static, shape()));
    let e = spawn(
        world,
        (
            a,
            RigidBody::Static,
            shape(),
            CollisionEventsEnabled,
            ActiveCollisionHooks::MODIFY_CONTACTS,
        ),
    );
    let old = key(world, e);
    assert_eq!(old, key(world, survivor));
    let expected = Flags::CONTACT_EVENTS | Flags::MODIFY_CONTACTS;
    assert_eq!(check(world, a, e, Kind::Static, Some(e)).flags, expected);
    let layers = CollisionLayers::from_bits(2, 4);
    world
        .entity_mut(e)
        .insert((Sensor, layers, ActiveCollisionHooks::all()));
    let proxy = check(world, a, e, Kind::Static, Some(e));
    assert_eq!(proxy.flags, expected | Flags::SENSOR | Flags::CUSTOM_FILTER);
    assert_eq!(proxy.layers, layers);
    world
        .entity_mut(e)
        .remove::<Sensor>()
        .insert(ActiveCollisionHooks::MODIFY_CONTACTS);
    assert_eq!(check(world, a, e, Kind::Static, Some(e)).flags, expected);
    let enlarged = EnlargedAabb::new(ColliderAabb {
        min: Vector::splat(-5.),
        max: Vector::splat(5.),
    });
    assert_ne!(world.get::<EnlargedAabb>(e).unwrap().get(), enlarged.get());
    // Replacement consumes the current cached box. Scheduled recomputation
    // after a shape edit is deliberately outside this observer test.
    let space = &mut world.resource_mut::<Sites>().into_inner().spaces[0];
    space.moves.clear();
    space.trees.static_tree.moved_proxies.clear();
    let before = world.resource::<Sites>().writes.len();
    world
        .commands()
        .entity(e)
        .insert((Collider::capsule(1., 3.), enlarged));
    world.flush();
    assert_eq!(world.resource::<Sites>().writes.len(), before + 1);
    assert_eq!(key(world, e), old);
    assert_eq!(check(world, a, e, Kind::Static, Some(e)).flags, expected);
    let other = check(world, b, survivor, Kind::Static, Some(survivor));
    assert_eq!(other.flags, Flags::empty());
    assert_eq!(other.layers, CollisionLayers::default());
    assert!(world.resource::<Sites>().refusals.is_empty());
}

// Compare all occupied slots and both movement indexes, including pending
// work on unrelated colliders. Writer count catches insert-then-undo.
#[derive(Debug, PartialEq)]
#[cfg(test)]
struct Snapshot {
    live: HashMap<Entity, Admission>,
    writes: usize,
    metadata_writes: usize,
    proxies: Vec<(
        Site,
        Key,
        Entity,
        Option<Entity>,
        Flags,
        CollisionLayers,
        Aabb,
    )>,
    moves: Vec<Vec<Key>>,
    pending: Vec<Vec<ProxyId>>,
}

#[cfg(test)]
fn snapshot(world: &World) -> Snapshot {
    let sites = world.resource::<Sites>();
    let mut result = Snapshot {
        live: sites.live.clone(),
        writes: sites.writes.len(),
        metadata_writes: sites.metadata_writes,
        proxies: vec![],
        moves: vec![],
        pending: vec![],
    };
    for s in &sites.spaces {
        result.moves.push(s.moves.proxies().to_vec());
        for kind in Kind::ALL {
            let tree = s.trees.tree_for_type(kind);
            result.pending.push(tree.moved_proxies.to_vec());
            for (index, p) in tree.proxies.iter() {
                let id = ProxyId::new(index as u32);
                result.proxies.push((
                    s.id.unwrap(),
                    Key::new(id, kind),
                    p.collider,
                    p.body,
                    p.flags,
                    p.layers,
                    tree.get_proxy_aabb(id).unwrap(),
                ));
            }
        }
    }
    result
}

#[cfg(test)]
fn refused(world: &mut World, operation: impl FnOnce(&mut World) -> Entity) {
    let before = snapshot(world);
    let count = world.resource::<Sites>().refusals.len();
    let entity = operation(world);
    world.flush();
    assert_eq!(snapshot(world), before);
    assert!(world.resource::<Sites>().refusals[count..].contains(&entity));
}

#[test]
fn site_admission_invalid_bindings() {
    let (mut app, [a, b]) = setup();
    let world = app.world_mut();
    let owner = spawn(world, (a, RigidBody::Dynamic, shape()));
    let other = spawn(world, (b, RigidBody::Dynamic, shape()));
    refused(world, |w| spawn(w, shape()));
    refused(world, |w| spawn(w, (OwnedBy(Entity::PLACEHOLDER), shape())));
    refused(world, |w| spawn(w, (b, OwnedBy(owner), shape())));
    refused(world, |w| {
        spawn(w, (OwnedBy(owner), ColliderOf { body: other }, shape()))
    });
    let child = spawn(world, (OwnedBy(owner), shape()));
    // An eventual native attachment must agree, even with an owner in the same site.
    let peer = spawn(world, (a, RigidBody::Static));
    for body in [other, peer] {
        refused(world, |w| {
            w.entity_mut(child).insert(ColliderOf { body }).id()
        });
    }
    refused(world, |w| w.entity_mut(child).insert(Sensor).id());
    world.entity_mut(child).insert(ColliderOf { body: owner });
    assert!(check(world, a, child, Kind::Dynamic, Some(owner)).is_sensor());
    refused(world, |w| w.entity_mut(owner).insert(b).id());
    refused(world, |w| {
        w.entity_mut(child)
            .insert(CollisionLayers::from_bits(1, 2))
            .id()
    });
    refused(world, |w| {
        w.entity_mut(owner).insert(RigidBody::Static).id()
    });
    world.entity_mut(owner).insert(a);
    refused(world, |w| w.entity_mut(child).insert(OwnedBy(other)).id());
    let original = key(world, child);
    let wrong = key(world, owner);
    assert_ne!(wrong, original);
    world.entity_mut(child).insert(OwnedBy(owner)).insert(wrong);
    refused(world, |w| w.entity_mut(child).insert(shape()).id());
    refused(world, |w| w.entity_mut(child).insert(ColliderDisabled).id());
    world
        .entity_mut(child)
        .insert(original)
        .remove::<Collider>();
    assert_eq!(key(world, child), Key::PLACEHOLDER);
    let before = snapshot(world);
    world
        .entity_mut(child)
        .remove::<ColliderDisabled>()
        .insert(ColliderOf { body: other });
    assert_eq!(snapshot(world), before);
    world.entity_mut(child).insert((OwnedBy(other), shape()));
    check(world, b, child, Kind::Dynamic, Some(other));
}

#[test]
fn site_admission_occupancy_and_stale_cleanup() {
    let (mut app, [a, b]) = setup();
    let world = app.world_mut();
    let e = spawn(world, (a, shape()));
    let survivor = spawn(world, (b, shape()));
    let old = world.resource::<Sites>().live[&e];
    world.entity_mut(e).remove::<(Site, Collider)>();
    let next = world.resource_mut::<Sites>().occupy(0, a.root);
    assert_ne!(a, next);
    refused(world, |w| spawn(w, (a, shape())));
    world.entity_mut(e).insert((next, shape()));
    // Same root, full entity and key. Only the occupancy distinguishes them.
    assert_eq!(
        world.resource::<Sites>().live[&e],
        Admission { site: next, ..old }
    );
    let stale_cleanup = |world: &mut World, mut stale: Admission| {
        refused(world, |w| {
            w.commands().queue(move |w: &mut World| {
                if let Some(mut writer) = w
                    .resource_mut::<Sites>()
                    .writer(stale.collider, Some(stale))
                {
                    writer.withdraw(stale.collider, &mut stale.key);
                }
            });
            stale.collider
        });
    };
    stale_cleanup(world, old);
    check(world, next, e, Kind::Standalone, None);
    world.despawn(e);
    let successor = spawn(world, (next, shape()));
    assert_eq!(key(world, successor), old.key);
    stale_cleanup(world, Admission { site: next, ..old });
    check(world, next, successor, Kind::Standalone, None);
    check(world, b, survivor, Kind::Standalone, None);
}

#[cfg(test)]
fn parity_app(ordinary: bool) -> (App, Option<Site>) {
    if ordinary {
        let mut app = App::new();
        app.init_schedule(PhysicsSchedule)
            .init_schedule(SubstepSchedule)
            .add_plugins((
                ColliderHierarchyPlugin,
                ColliderBackendPlugin::<Collider>::default(),
                ColliderTreePlugin::<Collider>::default(),
            ));
        (app, None)
    } else {
        let (app, [site, _]) = setup();
        (app, Some(site))
    }
}

#[test]
fn site_admission_ordinary_parity() {
    // Exercise the stock plugin and the same observer sequence without
    // advancing a schedule. Discard observes the pre-removal body flag.
    for ordinary in [true, false] {
        let (mut app, site) = parity_app(ordinary);
        let world = app.world_mut();
        let e = match site {
            Some(site) => spawn(world, (site, shape(), RigidBody::Dynamic)),
            None => spawn(world, (shape(), RigidBody::Dynamic)),
        };
        let assert_proxy = |world: &World, kind: Kind, expected: Flags| {
            let (trees, moves) = if ordinary {
                (
                    world.resource::<ColliderTrees>(),
                    world.resource::<MovedProxies>(),
                )
            } else {
                let space = &world.resource::<Sites>().spaces[0];
                (&space.trees, &space.moves)
            };
            let key = key(world, e);
            assert_eq!(key.tree_type(), kind);
            let proxy = trees.get_proxy(key).unwrap();
            assert_eq!(proxy.collider, e);
            assert_eq!(proxy.flags, expected);
            assert_eq!(moves.proxies(), &[key]);
            assert_eq!(&*trees.tree_for_type(kind).moved_proxies, &[key.id()]);
        };
        assert_proxy(world, Kind::Dynamic, Flags::empty());
        world.entity_mut(e).insert((Sensor, RigidBodyDisabled));
        assert_proxy(world, Kind::Dynamic, Flags::SENSOR);
        world.entity_mut(e).insert(RigidBodyDisabled);
        assert_proxy(world, Kind::Dynamic, Flags::SENSOR | Flags::BODY_DISABLED);
        world.entity_mut(e).remove::<RigidBodyDisabled>();
        assert_proxy(world, Kind::Dynamic, Flags::SENSOR | Flags::BODY_DISABLED);
        world.entity_mut(e).insert(RigidBody::Static);
        assert_proxy(world, Kind::Static, Flags::SENSOR);
        world.entity_mut(e).remove::<RigidBody>();
        assert_proxy(world, Kind::Standalone, Flags::SENSOR);
        world.entity_mut(e).insert(Disabled);
        assert_eq!(key(world, e), Key::PLACEHOLDER);
        world.entity_mut(e).remove::<Disabled>();
        assert_proxy(world, Kind::Standalone, Flags::SENSOR);
    }
}

#[test]
fn site_admission_participation() {
    for ordinary in [false, true] {
        for entity_marker in [false, true] {
            let (mut app, site) = parity_app(ordinary);
            let world = app.world_mut();
            let (e, peer) = if let Some(a) = site {
                let b = world.resource::<Sites>().spaces[1].id.unwrap();
                (
                    spawn(world, (a, shape())),
                    Some((b, spawn(world, (b, shape())))),
                )
            } else {
                (spawn(world, shape()), None)
            };
            let initial = key(world, e);
            let mut previous = None;
            let mut verify = |world: &mut World, enabled: bool, writes: usize| {
                world.increment_change_tick();
                world.flush();
                let (trees, moves) = if let Some((b, peer)) = peer {
                    check(world, b, peer, Kind::Standalone, None);
                    let sites = world.resource::<Sites>();
                    assert!(sites.refusals.is_empty());
                    assert_eq!(sites.writes.len(), writes + 1); // includes the peer
                    assert_eq!(sites.spaces[1].moves.proxies(), &[initial]);
                    assert_eq!(
                        &*sites.spaces[1].trees.standalone_tree.moved_proxies,
                        &[initial.id()]
                    );
                    assert_eq!(sites.live.contains_key(&e), enabled);
                    (&sites.spaces[0].trees, &sites.spaces[0].moves)
                } else {
                    // Even a publish immediately undone in the same flush
                    // would mark these ordinary resources changed.
                    let ticks = (
                        world.resource_ref::<ColliderTrees>().last_changed(),
                        world.resource_ref::<MovedProxies>().last_changed(),
                    );
                    if let Some((count, old)) = previous.replace((writes, ticks)) {
                        assert_eq!(ticks == old, writes == count);
                    }
                    (
                        world.resource::<ColliderTrees>(),
                        world.resource::<MovedProxies>(),
                    )
                };
                let tree = &trees.standalone_tree;
                assert_eq!(
                    key(world, e),
                    if enabled { initial } else { Key::PLACEHOLDER }
                );
                assert_eq!(tree.proxies.len(), usize::from(enabled));
                assert_eq!(
                    trees.get_proxy(initial).map(|p| p.collider),
                    enabled.then_some(e)
                );
                assert_eq!(moves.proxies(), enabled.then_some(initial).as_slice());
                assert_eq!(moves.contains(initial), enabled);
                assert_eq!(
                    &*tree.moved_proxies,
                    enabled.then_some(initial.id()).as_slice()
                );
            };
            verify(world, true, 1);
            for _ in 0..2 {
                if entity_marker {
                    world.commands().entity(e).insert(Disabled);
                } else {
                    world.commands().entity(e).insert(ColliderDisabled);
                }
                verify(world, false, 2);
            }
            world
                .commands()
                .entity(e)
                .insert((Disabled, ColliderDisabled));
            verify(world, false, 2);
            if entity_marker {
                world.commands().entity(e).remove::<Disabled>();
            } else {
                world.commands().entity(e).remove::<ColliderDisabled>();
            }
            verify(world, false, 2);
            world
                .commands()
                .entity(e)
                .remove::<(Disabled, ColliderDisabled)>();
            verify(world, true, 3);
            world
                .commands()
                .entity(e)
                .insert((Disabled, ColliderDisabled));
            verify(world, false, 4);
            world
                .commands()
                .entity(e)
                .remove::<(Disabled, ColliderDisabled)>();
            verify(world, true, 5);
            if entity_marker {
                world.commands().entity(e).insert(Disabled);
            } else {
                world.commands().entity(e).insert(ColliderDisabled);
            }
            verify(world, false, 6);
            world
                .commands()
                .entity(e)
                .remove::<(Collider, Disabled, ColliderDisabled)>();
            verify(world, false, 6);
        }
    }
}

#[test]
fn site_admission_body_migration_is_atomic() {
    body_retry(BodyEdit::Migrate);
    body_retry(BodyEdit::MigrateAfterRefresh);
}

#[test]
fn site_admission_body_flags_are_atomic() {
    body_retry(BodyEdit::SetFlag);
}

#[cfg(test)]
enum BodyEdit {
    Migrate,
    MigrateAfterRefresh,
    SetFlag,
}

#[cfg(test)]
fn body_retry(edit: BodyEdit) {
    let flags = matches!(edit, BodyEdit::SetFlag);
    for invalid in [0, 1] {
        let (mut app, [a, b]) = setup();
        let world = app.world_mut();
        let peer = spawn(world, (b, RigidBody::Dynamic, shape()));
        let body = spawn(world, (a, RigidBody::Dynamic));
        let children = [0, 1].map(|_| spawn(world, (OwnedBy(body), ColliderOf { body }, shape())));
        assert_eq!(
            world
                .get::<RigidBodyColliders>(body)
                .unwrap()
                .iter()
                .collect::<Vec<_>>(),
            children
        );
        if flags {
            // The subsequent replacement is the first Discard and must set the bit.
            world.entity_mut(body).insert(RigidBodyDisabled);
        }
        let keys = children.map(|e| key(world, e));
        for child in children {
            assert_eq!(
                check(world, a, child, Kind::Dynamic, Some(body)).flags,
                Flags::empty()
            );
        }
        world.entity_mut(children[invalid]).remove::<OwnedBy>();
        let update = |w: &mut World| {
            if flags {
                w.commands().entity(body).insert(RigidBodyDisabled);
            } else {
                w.commands().entity(body).insert(RigidBody::Kinematic);
            }
            body
        };
        refused(world, update);
        assert_eq!(children.map(|e| key(world, e)), keys);
        world.entity_mut(children[invalid]).insert(OwnedBy(body));
        if matches!(edit, BodyEdit::MigrateAfterRefresh) {
            // ECS kept the new body type. Refreshing just the first collider
            // must not let a retry skip its still-dynamic sibling.
            world.entity_mut(children[0]).insert(shape());
            check(world, a, children[0], Kind::Kinematic, Some(body));
            check(world, a, children[1], Kind::Dynamic, Some(body));
        }
        let before = snapshot(world);
        let refusals = world.resource::<Sites>().refusals.len();
        update(world);
        world.flush();
        let sites = world.resource::<Sites>();
        assert_eq!(sites.refusals.len(), refusals);
        assert_eq!(
            sites.writes.len() - before.writes,
            match edit {
                BodyEdit::Migrate => 4,
                BodyEdit::MigrateAfterRefresh => 2,
                BodyEdit::SetFlag => 0,
            }
        );
        assert_eq!(
            sites.metadata_writes - before.metadata_writes,
            if flags { 2 } else { 0 }
        );
        for child in children {
            let kind = if flags {
                Kind::Dynamic
            } else {
                Kind::Kinematic
            };
            assert_eq!(
                check(world, a, child, kind, Some(body)).flags,
                if flags {
                    Flags::BODY_DISABLED
                } else {
                    Flags::empty()
                }
            );
        }
        assert_eq!(
            check(world, b, peer, Kind::Dynamic, Some(peer)).flags,
            Flags::empty()
        );
    }
}

// Observe the synchronous writes inside one World::flush, including those of
// the ordinary plugin, without adding a resource or changing observer order.
#[cfg(test)]
type Publication = (Key, Entity, Option<Entity>, Flags, CollisionLayers);
#[cfg(test)]
thread_local! {
    static TRACE: RefCell<Option<Vec<Option<Publication>>>> = const { RefCell::new(None) };
}

#[cfg(test)]
pub(super) fn trace_write(key: Key, trees: &ColliderTrees) {
    TRACE.with_borrow_mut(|trace| {
        if let Some(trace) = trace {
            trace.push((key != Key::PLACEHOLDER).then(|| {
                let proxy = trees.get_proxy(key).unwrap();
                (key, proxy.collider, proxy.body, proxy.flags, proxy.layers)
            }));
        }
    });
}

#[cfg(test)]
fn trace_flush(world: &mut World) -> Vec<Option<Publication>> {
    TRACE.set(Some(Vec::new()));
    world.flush();
    TRACE.take().unwrap()
}

#[cfg(test)]
fn flush_publication(
    world: &mut World,
    site: Option<Site>,
    e: Entity,
    body: Option<Entity>,
    flags: Flags,
    layers: CollisionLayers,
) {
    let old = key(world, e);
    let writes = trace_flush(world);
    let key = key(world, e);
    let publication = Some((key, e, body, flags, layers));
    if old == Key::PLACEHOLDER {
        assert_eq!(writes, [publication]);
    } else {
        assert_eq!(writes, [None, publication]);
    }
    assert_ne!(key, Key::PLACEHOLDER);
    let kind = if body.is_some() {
        Kind::Dynamic
    } else {
        Kind::Standalone
    };
    assert_eq!(key.tree_type(), kind);
    let proxy = if let Some(site) = site {
        check(world, site, e, kind, body)
    } else {
        let trees = world.resource::<ColliderTrees>();
        assert_eq!(
            trees.iter_trees().map(|t| t.proxies.len()).sum::<usize>(),
            1
        );
        assert_eq!(world.resource::<MovedProxies>().proxies(), &[key]);
        assert_eq!(&*trees.tree_for_type(kind).moved_proxies, &[key.id()]);
        trees.get_proxy(key).unwrap()
    };
    assert_eq!(
        (proxy.collider, proxy.body, proxy.flags, proxy.layers),
        (e, body, flags, layers)
    );
}

#[cfg(test)]
fn disable<M: Component + Default>(world: &mut World, e: Entity) {
    world.commands().entity(e).insert(M::default());
    world.flush();
    assert_eq!(key(world, e), Key::PLACEHOLDER);
}

#[test]
fn site_admission_reenable_requires_surviving_binding() {
    fn exercise<M: Component + Default>() {
        for dependent in [false, true] {
            let (mut app, [a, b]) = setup();
            let world = app.world_mut();
            let owner = spawn(world, (a, RigidBody::Dynamic));
            let e = if dependent {
                spawn(world, (OwnedBy(owner), shape()))
            } else {
                spawn(world, (a, shape()))
            };
            let peer = spawn(world, (b, shape()));
            let original = key(world, e);
            assert_eq!(original, key(world, peer));
            disable::<M>(world, e);
            refused(world, |w| {
                if dependent {
                    w.commands().entity(e).remove::<(M, OwnedBy)>();
                } else {
                    w.commands().entity(e).remove::<(M, Site)>();
                }
                e
            });
            assert_eq!(key(world, e), Key::PLACEHOLDER);
            assert!(world.get::<Site>(e).is_none() && world.get::<OwnedBy>(e).is_none());
            check(world, b, peer, Kind::Standalone, None);
            if dependent {
                world.commands().entity(e).insert((OwnedBy(owner), shape()));
            } else {
                world.commands().entity(e).insert((a, shape()));
            }
            flush_publication(
                world,
                Some(a),
                e,
                None,
                Flags::empty(),
                CollisionLayers::default(),
            );
            assert_eq!(key(world, e), original);
            check(world, b, peer, Kind::Standalone, None);
        }
    }
    exercise::<ColliderDisabled>();
    exercise::<Disabled>();
}

#[test]
fn site_admission_reenable_uses_surviving_flags_and_layers() {
    fn exercise<M: Component + Default>() {
        for ordinary in [true, false] {
            let (mut app, site) = parity_app(ordinary);
            let world = app.world_mut();
            let layers = CollisionLayers::from_bits(2, 4);
            let bundle = (
                shape(),
                Sensor,
                layers,
                CollisionEventsEnabled,
                ActiveCollisionHooks::all(),
            );
            let e = match site {
                Some(a) => spawn(world, (a, bundle)),
                None => spawn(world, bundle),
            };
            disable::<M>(world, e);
            world.commands().entity(e).remove::<(M, Sensor)>();
            flush_publication(
                world,
                site,
                e,
                None,
                Flags::CONTACT_EVENTS | Flags::CUSTOM_FILTER | Flags::MODIFY_CONTACTS,
                layers,
            );
            world.entity_mut(e).insert(Sensor);
            disable::<M>(world, e);
            world.commands().entity(e).remove::<(
                M,
                CollisionLayers,
                CollisionEventsEnabled,
                ActiveCollisionHooks,
            )>();
            flush_publication(
                world,
                site,
                e,
                None,
                Flags::SENSOR,
                CollisionLayers::default(),
            );
        }
    }
    exercise::<ColliderDisabled>();
    exercise::<Disabled>();
}

#[test]
fn site_admission_reenable_drops_removed_attachment() {
    fn exercise<M: Component + Default>() {
        for ordinary in [true, false] {
            let (mut app, site) = parity_app(ordinary);
            let world = app.world_mut();
            let body = match site {
                Some(a) => spawn(world, (a, RigidBody::Dynamic, RigidBodyDisabled)),
                None => spawn(world, (RigidBody::Dynamic, RigidBodyDisabled)),
            };
            let bundle = (shape(), ColliderOf { body }, Sensor);
            let child = match site {
                Some(_) => spawn(world, (OwnedBy(body), bundle)),
                None => spawn(world, bundle),
            };
            assert!(key(world, child).is_dynamic());
            disable::<M>(world, child);
            world.commands().entity(child).remove::<(M, ColliderOf)>();
            flush_publication(
                world,
                site,
                child,
                None,
                Flags::SENSOR,
                CollisionLayers::default(),
            );
            assert!(world.get::<ColliderOf>(child).is_none());
            if site.is_some() {
                assert_eq!(world.resource::<Sites>().live[&child].owner, body);
            }
        }
    }
    exercise::<ColliderDisabled>();
    exercise::<Disabled>();
}

#[test]
fn site_admission_reenable_self_body_flags() {
    fn exercise<M: Component + Default>() {
        for ordinary in [true, false] {
            let (mut app, site) = parity_app(ordinary);
            let world = app.world_mut();
            let bundle = (shape(), RigidBody::Dynamic, RigidBodyDisabled);
            let e = match site {
                Some(a) => spawn(world, (a, bundle)),
                None => spawn(world, bundle),
            };
            disable::<M>(world, e);
            world.commands().entity(e).remove::<M>();
            flush_publication(
                world,
                site,
                e,
                Some(e),
                Flags::BODY_DISABLED,
                CollisionLayers::default(),
            );
            disable::<M>(world, e);
            world
                .commands()
                .entity(e)
                .remove::<(M, RigidBodyDisabled)>();
            flush_publication(
                world,
                site,
                e,
                Some(e),
                Flags::empty(),
                CollisionLayers::default(),
            );
        }
    }
    exercise::<ColliderDisabled>();
    exercise::<Disabled>();
}

#[test]
fn site_admission_active_detach() {
    for ordinary in [true, false] {
        let (mut app, site) = parity_app(ordinary);
        let world = app.world_mut();
        let body = match site {
            Some(a) => spawn(world, (a, RigidBody::Dynamic)),
            None => spawn(world, RigidBody::Dynamic),
        };
        let layers = CollisionLayers::from_bits(2, 4);
        let bundle = (
            shape(),
            ColliderOf { body },
            layers,
            Sensor,
            CollisionEventsEnabled,
            ActiveCollisionHooks::all(),
        );
        let child = match site {
            Some(_) => spawn(world, (OwnedBy(body), bundle)),
            None => spawn(world, bundle),
        };
        let interacts = |w: &World| {
            let trees = if ordinary {
                w.resource::<ColliderTrees>()
            } else {
                &w.resource::<Sites>().spaces[0].trees
            };
            trees
                .get_proxy(key(w, child))
                .unwrap()
                .layers
                .interacts_with(CollisionLayers::default())
        };
        assert!(key(world, child).is_dynamic());
        assert!(!interacts(world));
        world
            .commands()
            .entity(child)
            .remove::<(ColliderOf, CollisionLayers)>();
        let flags = Flags::CUSTOM_FILTER | Flags::MODIFY_CONTACTS | Flags::CONTACT_EVENTS;
        flush_publication(
            world,
            site,
            child,
            None,
            flags | Flags::SENSOR,
            CollisionLayers::default(),
        );
        assert!(interacts(world));

        // Reverse the bundle order as well. The detach publishes the full
        // surviving state without a separate sensor edit to either proxy.
        for sensor_first in [false, true] {
            world
                .entity_mut(child)
                .insert((ColliderOf { body }, Sensor, layers));
            let edits = site.map(|_| world.resource::<Sites>().metadata_writes);
            if sensor_first {
                world
                    .commands()
                    .entity(child)
                    .remove::<(Sensor, ColliderOf)>();
            } else {
                world
                    .commands()
                    .entity(child)
                    .remove::<(ColliderOf, Sensor)>();
            }
            flush_publication(world, site, child, None, flags, layers);
            assert_eq!(
                site.map(|_| world.resource::<Sites>().metadata_writes),
                edits
            );
        }

        world
            .entity_mut(child)
            .insert((ColliderOf { body }, Sensor));
        let edits = site.map(|_| world.resource::<Sites>().metadata_writes);
        world
            .commands()
            .entity(child)
            .remove::<(ColliderOf, Sensor, Collider)>();
        assert_eq!(trace_flush(world), [None]);
        assert_eq!(key(world, child), Key::PLACEHOLDER);
        if ordinary {
            assert!(
                world
                    .resource::<ColliderTrees>()
                    .iter_trees()
                    .all(|t| t.proxies.is_empty() && t.moved_proxies.is_empty())
            );
            assert!(world.resource::<MovedProxies>().proxies().is_empty());
        } else {
            let sites = world.resource::<Sites>();
            assert_eq!(Some(sites.metadata_writes), edits);
            assert!(sites.live.is_empty() && sites.refusals.is_empty());
        }
    }
}

#[test]
fn site_admission_active_detach_loses_owner() {
    let (mut app, [a, b]) = setup();
    let world = app.world_mut();
    let body = spawn(world, (a, RigidBody::Dynamic));
    let child = spawn(world, (OwnedBy(body), ColliderOf { body }, shape()));
    let peer = spawn(world, (b, RigidBody::Dynamic, shape()));
    let initial = key(world, child);
    assert_eq!(initial, key(world, peer));
    refused(world, |w| {
        w.commands().entity(child).remove::<(ColliderOf, OwnedBy)>();
        child
    });
    assert_eq!(key(world, child), initial);
    check(world, a, child, Kind::Dynamic, Some(body));
    check(world, b, peer, Kind::Dynamic, Some(peer));
    world.commands().entity(child).remove::<Collider>();
    assert_eq!(trace_flush(world), [None]);
    assert_eq!(key(world, child), Key::PLACEHOLDER);
    check(world, b, peer, Kind::Dynamic, Some(peer));
}

#[test]
fn site_admission_active_sensor_loses_site() {
    let (mut app, [a, b]) = setup();
    let world = app.world_mut();
    let e = spawn(world, (a, shape(), Sensor));
    let peer = spawn(world, (b, shape()));
    let initial = key(world, e);
    assert_eq!(initial, key(world, peer));
    refused(world, |w| {
        w.commands().entity(e).remove::<(Sensor, Site)>();
        e
    });
    assert_eq!(key(world, e), initial);
    assert!(check(world, a, e, Kind::Standalone, None).is_sensor());
    assert!(!check(world, b, peer, Kind::Standalone, None).is_sensor());
    world.commands().entity(e).remove::<Collider>();
    assert_eq!(trace_flush(world), [None]);
    check(world, b, peer, Kind::Standalone, None);
}

#[test]
fn site_admission_active_body_loses_site() {
    body_loses_site(None);
}

#[test]
fn site_admission_retag_during_flag_discard() {
    for site_first in [true, false] {
        body_loses_site(Some(site_first));
    }
}

#[cfg(test)]
fn body_loses_site(site_first: Option<bool>) {
    let (mut app, [a, b]) = setup();
    let world = app.world_mut();
    let body = spawn(world, (a, RigidBody::Dynamic));
    let children = [0, 1].map(|_| spawn(world, (OwnedBy(body), ColliderOf { body }, shape())));
    let peer = spawn(world, (b, RigidBody::Dynamic, shape()));
    let keys = children.map(|e| key(world, e));
    assert_eq!(keys[0], key(world, peer));
    world.commands().entity(body).insert(RigidBodyDisabled);
    world.flush();
    for child in children {
        assert_eq!(
            check(world, a, child, Kind::Dynamic, Some(body)).flags,
            Flags::empty()
        );
    }
    refused(world, |w| {
        let mut commands = w.commands();
        let mut entity = commands.entity(body);
        match site_first {
            None => entity.remove::<(RigidBodyDisabled, Site)>(),
            Some(true) => entity.insert((b, RigidBodyDisabled)),
            Some(false) => entity.insert((RigidBodyDisabled, b)),
        };
        body
    });
    assert_eq!(children.map(|e| key(world, e)), keys);
    check(world, b, peer, Kind::Dynamic, Some(peer));

    assert_eq!(key(world, peer), keys[0]);
    if site_first.is_some() {
        assert_eq!(world.get::<Site>(body), Some(&b));
    } else {
        // With authority restored, Discard still sees the old body marker.
        world.commands().entity(body).insert((a, RigidBodyDisabled));
        world.flush();
        let before = snapshot(world);
        world.commands().entity(body).remove::<RigidBodyDisabled>();
        assert!(trace_flush(world).is_empty());
        let after = snapshot(world);
        assert_eq!(after.metadata_writes, before.metadata_writes + 2);
        assert_eq!(after.moves, before.moves);
        assert_eq!(after.pending, before.pending);
        for child in children {
            assert_eq!(
                check(world, a, child, Kind::Dynamic, Some(body)).flags,
                Flags::BODY_DISABLED
            );
        }
        assert_eq!(
            check(world, b, peer, Kind::Dynamic, Some(peer)).flags,
            Flags::empty()
        );

        world.commands().entity(body).remove::<Site>();
        world.flush();
    }
    // Both a missing site and a rejected retag leave withdrawal authorized.
    for child in children {
        world.commands().entity(child).remove::<Collider>();
    }
    assert_eq!(trace_flush(world), [None, None]);
    assert!(
        world.resource::<Sites>().spaces[0]
            .moves
            .proxies()
            .is_empty()
    );
    check(world, b, peer, Kind::Dynamic, Some(peer));
}

#[cfg(test)]
enum Migration {
    BodyOnly,
    ShapeFirst,
    BodyFirst,
}

#[test]
fn site_admission_self_migration() {
    for ordinary in [true, false] {
        for edit in [Migration::ShapeFirst, Migration::BodyFirst] {
            self_migration(ordinary, false, edit);
        }
    }
}

#[test]
fn site_admission_self_migration_refuses_invalid_sibling() {
    for edit in [
        Migration::BodyOnly,
        Migration::ShapeFirst,
        Migration::BodyFirst,
    ] {
        self_migration(false, true, edit);
    }
}

#[cfg(test)]
fn self_migration(ordinary: bool, invalid: bool, edit: Migration) {
    let (mut app, site) = parity_app(ordinary);
    let world = app.world_mut();
    let (body, child, peer) = if let Some(a) = site {
        let b = world.resource::<Sites>().spaces[1].id.unwrap();
        let body = spawn(world, (a, RigidBody::Dynamic, shape()));
        let child = spawn(world, (OwnedBy(body), ColliderOf { body }, shape()));
        let peer = spawn(world, (b, RigidBody::Dynamic, shape()));
        assert_eq!(key(world, body), key(world, peer));
        (body, child, Some((b, peer)))
    } else {
        let body = spawn(world, (RigidBody::Dynamic, shape()));
        let child = spawn(world, (ColliderOf { body }, shape()));
        (body, child, None)
    };
    assert!(world.get::<ChildOf>(child).is_none());
    assert!(
        world
            .get::<RigidBodyColliders>(body)
            .unwrap()
            .iter()
            .eq([body, child])
    );
    let keys = [body, child].map(|e| key(world, e));
    assert!(keys.iter().all(|k| k.tree_type() == Kind::Dynamic));
    let update = |w: &mut World| {
        let mut commands = w.commands();
        let mut entity = commands.entity(body);
        match edit {
            Migration::BodyOnly => entity.insert(RigidBody::Kinematic),
            Migration::ShapeFirst => entity.insert((shape(), RigidBody::Kinematic)),
            Migration::BodyFirst => entity.insert((RigidBody::Kinematic, shape())),
        };
        body
    };
    if invalid {
        world.commands().entity(child).remove::<OwnedBy>();
        world.flush();
        refused(world, update);
        assert_eq!([body, child].map(|e| key(world, e)), keys);
        let (b, other) = peer.unwrap();
        assert_eq!(key(world, other), keys[0]);
        check(world, b, other, Kind::Dynamic, Some(other));
        for e in [body, child] {
            check(world, site.unwrap(), e, Kind::Dynamic, Some(body));
        }
        world.commands().entity(child).insert(OwnedBy(body));
        world.flush();
    }
    let refusals = world.get_resource::<Sites>().map(|s| s.refusals.len());
    update(world);
    let writes = trace_flush(world);
    assert_eq!(writes.iter().filter(|p| p.is_none()).count(), 2);
    assert_eq!(writes.iter().flatten().filter(|p| p.1 == child).count(), 1);
    // The hierarchy refresh republishes the self collider after the body edit.
    // A shape insert may also resize it, depending on observer order.
    let self_writes = writes.iter().flatten().filter(|p| p.1 == body).count();
    assert!((2..=3).contains(&self_writes));
    for (k, e, owner, flags, layers) in writes.into_iter().flatten() {
        assert_eq!(k.tree_type(), Kind::Kinematic);
        assert_eq!(
            (k, owner, flags, layers),
            (
                key(world, e),
                Some(body),
                Flags::empty(),
                CollisionLayers::default()
            )
        );
    }
    assert_eq!(
        world.get_resource::<Sites>().map(|s| s.refusals.len()),
        refusals
    );
    if let Some((b, peer)) = peer {
        assert_eq!(keys[0], key(world, peer));
        check(world, b, peer, Kind::Dynamic, Some(peer));
    }
    for e in [body, child] {
        if let Some(a) = site {
            check(world, a, e, Kind::Kinematic, Some(body));
        } else {
            let trees = world.resource::<ColliderTrees>();
            let moves = world.resource::<MovedProxies>();
            let k = key(world, e);
            let proxy = trees.get_proxy(k).unwrap();
            assert_eq!((proxy.collider, proxy.body), (e, Some(body)));
            assert!(moves.contains(k));
            assert_eq!(moves.proxies().len(), 2);
            assert_eq!(trees.tree_for_type(Kind::Kinematic).proxies.len(), 2);
            assert!(
                trees
                    .tree_for_type(Kind::Kinematic)
                    .moved_proxies
                    .contains(&k.id())
            );
            assert!(trees.tree_for_type(Kind::Dynamic).proxies.is_empty());
            assert!(trees.tree_for_type(Kind::Dynamic).moved_proxies.is_empty());
        }
    }
}

#[cfg(test)]
mod site_routing;
