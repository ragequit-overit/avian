//! Closed test composition. Check all retained slots on entry, including
//! stationary targets. An invalid target must not turn a sweep into a miss.
use super::*;
use core::sync::atomic::Ordering;

#[derive(Resource)]
pub(crate) struct ClosedStep;

#[derive(SystemParam)]
struct Authority<'w, 's> {
    bindings: Bindings<'w, 's>,
    enabled: Query<'w, 's, Entity>,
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
    fn valid(&self, sites: &Sites, space: &Space) -> bool {
        let Some(site) = space.id else { return false };
        // The live admissions and native slots must agree in both
        // directions, including keys still pending from the solver.
        let mut residents = 0;
        self.enabled.contains(site.root)
            && sites.live.values().filter(|a| a.site == site).all(|a| {
                residents += 1;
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
            && space
                .moves
                .proxies()
                .iter()
                .all(|&key| space.trees.get_proxy(key).is_some())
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

    pub(crate) fn finish(&mut self) {
        // Reopen spatial reads only after native refit. Spaces skipped
        // locally still have their own retry flag.
        *self.sites.awaiting_refit.get_mut() = false;
        for (s, ready) in self.sites.spaces.iter_mut().zip(self.ready) {
            if ready {
                s.retry = false;
            }
        }
    }
}

#[derive(SystemParam)]
pub(crate) struct Reads<'w, 's> {
    sites: Res<'w, Sites>,
    authority: Authority<'w, 's>,
}

impl Reads<'_, '_> {
    fn ready(&self, space: &Space) -> bool {
        !space.retry && self.authority.valid(&self.sites, space)
    }

    pub(crate) fn collect(&self, mut f: impl FnMut(&ColliderTrees, &MovedProxies)) {
        for space in &self.sites.spaces {
            if self.ready(space) {
                f(&space.trees, &space.moves);
            }
        }
    }
}

// Collection cannot withdraw an existing candidate from the shared
// narrow phase. Refuse entry before advancing physics time if any retained
// pair belongs to a space that cannot be serviced. Unpaired spaces may
// still be withheld locally by the update and collection systems.
pub(super) fn may_advance(reads: Reads, graph: Res<ContactGraph>) -> bool {
    let sites = &reads.sites;
    // This read-only run condition precedes every attempted step. If it
    // refuses, the outer casters still run but neither bounds pass does.
    // Repairing a binding alone cannot publish intervening pose edits.
    sites.awaiting_refit.store(true, Ordering::Relaxed);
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
        if self.reads.sites.awaiting_refit.load(Ordering::Relaxed) {
            return false;
        }
        if self
            .reads
            .sites
            .spaces
            .iter()
            .any(|s| s.id == Some(site) && self.reads.ready(s))
        {
            *self.selected = Some(site);
            return true;
        }
        false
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
