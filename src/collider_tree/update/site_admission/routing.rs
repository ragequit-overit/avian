//! Closed test composition. Check all retained slots on entry, including
//! stationary targets. An invalid target must not turn a sweep into a miss.
use super::*;
use core::sync::atomic::{AtomicUsize, Ordering};

// Optional passive probes at the validation sites. Traversal has its
// own counter in Space, after selection has succeeded.
#[derive(Resource, Default)]
pub(super) struct Checks {
    pub complete: AtomicUsize,
    pub participants: AtomicUsize,
    pub spaces: [Lookups; 2],
}

#[derive(Default)]
pub(super) struct Lookups {
    pub bindings: AtomicUsize,
    pub slots: AtomicUsize,
    pub leaves: AtomicUsize,
}

#[derive(Resource)]
pub(crate) struct ClosedStep;

#[derive(SystemParam)]
struct Authority<'w, 's> {
    checks: Option<Res<'w, Checks>>,
    bindings: Bindings<'w, 's>,
    enabled: Query<'w, 's, Entity>,
    participants: Query<
        'w,
        's,
        (Entity, Option<&'static ColliderOf>),
        (With<Collider>, Without<ColliderDisabled>),
    >,
    attached: Query<'w, 's, (Entity, &'static RigidBodyColliders), With<RigidBody>>,
    has_collider: Query<'w, 's, (), With<Collider>>,
    bodies: Query<'w, 's, (&'static RigidBody, Has<RigidBodyDisabled>)>,
    colliders: Query<
        'w,
        's,
        (
            &'static Key,
            Option<&'static CollisionLayers>,
            Has<Sensor>,
            Has<CollisionEventsEnabled>,
            Option<&'static ActiveCollisionHooks>,
        ),
        (With<Collider>, Without<ColliderDisabled>),
    >,
}

impl Authority<'_, '_> {
    fn lookups(&self, sites: &Sites, space: &Space) -> Option<&Lookups> {
        let checks = self.checks.as_ref()?;
        let i = sites
            .spaces
            .iter()
            .position(|s| core::ptr::eq(s, space))
            .unwrap();
        Some(&checks.spaces[i])
    }

    // Automatic CCD can move an unpaired body. Check enabled participants
    // too, even if publication failed before obtaining a native key.
    fn links(&self, sites: &Sites, scope: Option<Site>) -> bool {
        // Coverage needs ECS metadata even for entities missing from
        // admissions. A retained peer may also have been retagged into
        // the requested space. Never dereference its key here.
        self.participants.iter().all(|(e, attachment)| {
            if let Some(checks) = &self.checks {
                checks.participants.fetch_add(1, Ordering::Relaxed);
            }
            let Some(a) = sites.live.get(&e) else {
                return false;
            };
            if scope.is_some_and(|site| a.site != site) {
                return resolve(&self.bindings, e, a.key, Membership::Current) == Some(*a);
            }
            if !sites.spaces.iter().any(|s| s.id == Some(a.site)) {
                return false;
            }
            match attachment {
                Some(c) => {
                    c.body == a.owner
                        && self
                            .attached
                            .get(c.body)
                            .is_ok_and(|(_, list)| list.contains(&e))
                }
                // A body with its own enabled shape requires the self
                // relationship, even if the last reverse list just vanished.
                None => !self.bodies.contains(e),
            }
        }) && self.attached.iter().all(|(owner, list)| {
            if let Some(site) = scope
                && self.bindings.get(owner).unwrap().0 != Some(&site)
            {
                return true;
            }
            list.iter().all(|e| {
                self.participants
                    .get(e)
                    .map_or(true, |(_, c)| c.is_some_and(|c| c.body == owner))
            })
        })
    }

    fn valid(&self, sites: &Sites, space: &Space) -> bool {
        let Some(site) = space.id else { return false };
        // The live admissions and native slots must agree in both
        // directions, including keys still pending from the solver.
        let checks = self.lookups(sites, space);
        let mut residents = 0;
        self.enabled.contains(site.root)
            && sites.live.values().filter(|a| a.site == site).all(|a| {
                residents += 1;
                if let Some(c) = checks {
                    c.bindings.fetch_add(1, Ordering::Relaxed);
                }
                let Ok((&key, layers, sensor, events, hooks)) = self.colliders.get(a.collider)
                else {
                    return false;
                };
                if key != a.key
                    || key == Key::PLACEHOLDER
                    || !self.enabled.contains(a.owner)
                    || resolve(&self.bindings, a.collider, key, Membership::Current) != Some(*a)
                {
                    return false;
                }
                if let Some(c) = checks {
                    c.slots.fetch_add(1, Ordering::Relaxed);
                }
                let Some(proxy) = space.trees.get_proxy(key) else {
                    return false;
                };
                let body = self.bindings.get(a.collider).unwrap().2.map(|c| c.body);
                let (kind, disabled) = match body {
                    Some(body) => match self.bodies.get(body) {
                        Ok((&rb, disabled)) => (Kind::from_body(Some(rb)), disabled),
                        Err(_) => return false,
                    },
                    None => (Kind::Standalone, false),
                };
                proxy.collider == a.collider
                    && proxy.body == body
                    && kind == key.tree_type()
                    && proxy.layers == layers.copied().unwrap_or_default()
                    && proxy.flags
                        == Flags::new(sensor, disabled, events, hooks.copied().unwrap_or_default())
            })
            && residents
                == space
                    .trees
                    .iter_trees()
                    .map(|t| t.proxies.len())
                    .sum::<usize>()
            && space.moves.proxies().iter().all(|&key| {
                if let Some(c) = checks {
                    c.slots.fetch_add(1, Ordering::Relaxed);
                }
                space.trees.get_proxy(key).is_some()
            })
    }
}

// On the first valid pre-step, recover the solver publication skipped
// during refusal. Use the current attachment and awake body, including
// angular motion of off-center children, just like the post-solve pass.
#[derive(SystemParam)]
pub struct Recovery<'w, 's> {
    attachments: Query<'w, 's, &'static ColliderOf>,
    motions: Query<'w, 's, SpeculativeMotion<'static>, With<SolverBodyIndex>>,
    time: Res<'w, Time>,
}

impl Recovery<'_, '_> {
    pub(crate) fn motion(&self, entity: Entity) -> Option<(SpeculativeMotion<'_>, f32)> {
        let owner = self.attachments.get(entity).ok()?.body;
        Some((self.motions.get(owner).ok()?, self.time.delta_secs()))
    }
}

#[derive(SystemParam)]
pub struct Writes<'w, 's> {
    sites: ResMut<'w, Sites>,
    authority: Authority<'w, 's>,
}

pub(crate) struct Batch<'a> {
    sites: &'a mut Sites,
    ready: [bool; 2],
}

impl<'w> Writes<'w, '_> {
    pub(crate) fn begin(self, after_collection: bool) -> Batch<'w> {
        let sites = self.sites.into_inner();
        let ready = sites
            .spaces
            .each_ref()
            .map(|space| self.authority.valid(sites, space) && !(after_collection && space.retry));
        for (space, valid) in sites.spaces.iter_mut().zip(ready) {
            // A refused step still advances LastPhysicsTick. Refresh all
            // bounds in this space on its next valid pre-step pass.
            space.retry |= !valid;
        }
        Batch { sites, ready }
    }
}

impl Batch<'_> {
    pub(crate) fn each(
        &mut self,
        mut f: impl FnMut(&mut ColliderTrees, &mut MovedProxies, &mut EnlargedProxies),
    ) {
        for (s, ready) in self.sites.spaces.iter_mut().zip(self.ready) {
            if ready {
                f(&mut s.trees, &mut s.moves, &mut s.scratch);
            }
        }
    }

    pub(crate) fn select(
        &self,
        entity: Entity,
        key: Key,
    ) -> Option<(&ColliderTrees, &EnlargedProxies, bool)> {
        let admission = self.sites.live.get(&entity)?;
        let index = self
            .sites
            .spaces
            .iter()
            .position(|s| s.id == Some(admission.site))?;
        let space = &self.sites.spaces[index];
        (self.ready[index] && admission.key == key).then_some((
            &space.trees,
            &space.scratch,
            space.retry,
        ))
    }

    pub(crate) fn finish(&mut self, kinds: &[Kind]) {
        // Reopen spatial reads only after native refit. Spaces skipped
        // locally still have their own retry flag.
        self.sites.awaiting_refit = false;
        for (s, ready) in self.sites.spaces.iter_mut().zip(self.ready) {
            if ready {
                // Count actual refits, including moves of already pending IDs.
                for &kind in kinds {
                    if s.scratch.bit_vec_for_type(kind).global.count_ones() != 0 {
                        s.inputs[kind as usize].invalidate();
                    }
                }
                s.retry = false;
            }
        }
    }
}

#[derive(SystemParam)]
pub(crate) struct Reads<'w, 's> {
    sites: Res<'w, Sites>,
    authority: Authority<'w, 's>,
    maintenance: Option<Res<'w, maintenance::Jobs>>,
}

impl Reads<'_, '_> {
    fn ready(&self, space: &Space) -> bool {
        !space.retry && self.authority.valid(&self.sites, space)
    }

    fn searchable(&self, space: &Space) -> bool {
        self.ready(space)
            && maintenance::supported(&space.trees, self.authority.lookups(&self.sites, space))
    }

    fn complete(&self) -> bool {
        if let Some(checks) = &self.authority.checks {
            checks.complete.fetch_add(1, Ordering::Relaxed);
        }
        self.authority.links(&self.sites, None)
            && self.sites.spaces.iter().all(|s| self.searchable(s))
    }

    pub(crate) fn sweep(&self, body: Entity, list: &RigidBodyColliders) -> Option<&ColliderTrees> {
        // A colliderless body (including all-disabled children) has no sweep.
        let collider = list
            .iter()
            .find(|&e| self.authority.participants.contains(e))?;
        let a = self.sites.live.get(&collider).expect("unadmitted sweep");
        assert_eq!(a.owner, body);
        let space = self
            .sites
            .spaces
            .iter()
            .find(|s| s.id == Some(a.site))
            .unwrap();
        Some(&space.trees)
    }

    // Cross-check the actual tree reference against the body's current
    // binding, independently of the collider used to select it. This also
    // observes empty traversals where there will be no proxy callback.
    pub(crate) fn check_entry(&self, body: Entity, tree: &ColliderTree) {
        let (Some(site), None, _, true) = self.authority.bindings.get(body).unwrap() else {
            panic!("missing sweep owner");
        };
        assert!(
            self.sites.spaces.iter().any(
                |s| s.id == Some(*site) && s.trees.iter_trees().any(|t| core::ptr::eq(t, tree))
            )
        );
    }

    pub(crate) fn check_sweeps(&self) {
        assert!(self.maintenance.is_some() && !self.sites.awaiting_refit && self.complete());
    }

    pub(crate) fn collect(&self, mut f: impl FnMut(&ColliderTrees, &MovedProxies)) {
        for space in &self.sites.spaces {
            if self.ready(space) {
                f(&space.trees, &space.moves);
            }
        }
    }
}

// Run outside the guarded set so a refused step leaves spatial reads
// closed even if the binding is repaired before the next native refit.
pub(super) fn close_spatial_reads(mut sites: ResMut<Sites>) {
    sites.awaiting_refit = true;
}

// Collection cannot withdraw an existing candidate from the shared
// narrow phase. Refuse entry before advancing physics time if any retained
// pair belongs to a space that cannot be serviced. Unpaired spaces may
// still be withheld locally by the update and collection systems.
pub(super) fn may_advance(
    mut reads: Reads,
    graph: Res<ContactGraph>,
    settings: Option<Res<ColliderTreeOptimization>>,
) -> bool {
    // Run conditions must stay read-only even with validation probes installed.
    // Drop only this invocation's handle before either validation path.
    reads.authority.checks = None;
    if reads.maintenance.is_some() {
        maintenance::check_settings(&settings.unwrap());
        if !reads.complete() {
            return false;
        }
    }
    let sites = &reads.sites;
    let mut paired = [false; 2];
    for pair in graph.active_pairs().iter().chain(graph.sleeping_pairs()) {
        let (Some(a), Some(b)) = (
            sites.live.get(&pair.collider1),
            sites.live.get(&pair.collider2),
        ) else {
            return false;
        };
        let Some(index) = sites.spaces.iter().position(|s| s.id == Some(a.site)) else {
            return false;
        };
        if a.site != b.site {
            return false;
        }
        paired[index] = true;
    }
    sites
        .spaces
        .iter()
        .zip(paired)
        .all(|(space, paired)| !paired || reads.ready(space))
}

#[derive(SystemParam)]
pub(crate) struct Selection<'w, 's> {
    reads: Reads<'w, 's>,
    selected: Local<'s, Option<Site>>,
}

impl Selection<'_, '_> {
    fn enter(&mut self, site: Site) -> bool {
        *self.selected = None;
        let reads = &self.reads;
        if reads.sites.awaiting_refit {
            return false;
        }
        let Some(space) = reads.sites.spaces.iter().find(|s| s.id == Some(site)) else {
            return false;
        };
        let ready = if reads.maintenance.is_some() {
            reads.authority.links(&reads.sites, Some(site)) && reads.searchable(space)
        } else {
            reads.ready(space)
        };
        *self.selected = ready.then_some(site);
        ready
    }

    pub(crate) fn caster(&mut self, entity: Entity) -> bool {
        *self.selected = None;
        let reads = &self.reads;
        let key = reads
            .sites
            .live
            .get(&entity)
            .map_or(Key::PLACEHOLDER, |a| a.key);
        let Some(a) = resolve(&reads.authority.bindings, entity, key, Membership::Current) else {
            return false;
        };
        if (key == Key::PLACEHOLDER && reads.authority.has_collider.contains(entity))
            || !reads.authority.enabled.contains(a.owner)
            || !reads.sites.owner_agrees(&a)
            || reads.sites.live.get(&entity).is_some_and(|old| old != &a)
        {
            return false;
        }
        self.enter(a.site)
    }

    pub(crate) fn leave(&mut self) {
        *self.selected = None;
    }

    pub(crate) fn trees(&self) -> &ColliderTrees {
        let site = self
            .selected
            .expect("unqualified spatial query in a routed step");
        let space = self
            .reads
            .sites
            .spaces
            .iter()
            .find(|s| s.id == Some(site))
            .unwrap();
        &space.trees
    }

    pub(crate) fn visit(&self, tree: &ColliderTree) {
        let space = self
            .reads
            .sites
            .spaces
            .iter()
            .find(|s| s.id == *self.selected)
            .unwrap();
        assert!(space.trees.iter_trees().any(|t| core::ptr::eq(t, tree)));
        space.visits.fetch_add(1, Ordering::Relaxed);
    }
}

// Scope the selection to the complete operation, including every nested
// depenetration and slide query. Refusal is distinct from an empty result.
impl MoveAndSlide<'_, '_> {
    pub(super) fn at_site<T>(&mut self, site: Site, run: impl FnOnce(&Self) -> T) -> Option<T> {
        if !self.spatial_query.selection.as_mut()?.enter(site) {
            return None;
        }
        let result = run(self);
        self.spatial_query.selection.as_mut().unwrap().leave();
        Some(result)
    }
}

#[derive(Resource, Default)]
pub(crate) struct Sweeps(pub Vec<(Entity, [usize; 4], Option<(Entity, Entity)>, f32)>);
