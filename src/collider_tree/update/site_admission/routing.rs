//! Check retained slots at the shared step boundary, including
//! stationary targets. An invalid target must not turn a sweep into a miss.
use super::*;
#[cfg(test)]
use core::sync::atomic::{AtomicUsize, Ordering};

// Optional passive probes at the validation sites. Traversal has its
// own counter in Space, after selection has succeeded.
#[cfg(test)]
#[derive(Resource, Default)]
pub(super) struct Checks {
    pub selections: AtomicUsize,
    pub casters: AtomicUsize,
    pub complete: AtomicUsize,
    pub participants: AtomicUsize,
    pub spaces: [Lookups; 2],
}

#[cfg(test)]
#[derive(Default)]
pub(super) struct Lookups {
    pub bindings: AtomicUsize,
    pub slots: AtomicUsize,
    pub leaves: AtomicUsize,
}

#[cfg(test)]
#[derive(Resource)]
pub(crate) struct ClosedStep;

// Presence checks must not filter malformed entities out of preflight.
// Has reads archetype membership without accessing either pose value.
type PosePresence = (Has<Position>, Has<Rotation>);

#[derive(SystemParam)]
struct Authority<'w, 's> {
    #[cfg(test)]
    checks: Option<Res<'w, Checks>>,
    bindings: Bindings<'w, 's>,
    enabled: Query<'w, 's, Entity>,
    participants: Query<
        'w,
        's,
        (Entity, Option<&'static ColliderOf>, PosePresence),
        (With<Collider>, Without<ColliderDisabled>),
    >,
    attached: Query<'w, 's, (Entity, &'static RigidBodyColliders), With<RigidBody>>,
    body_entities: Query<'w, 's, (Entity, Has<RigidBodyDisabled>, PosePresence), With<RigidBody>>,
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
    #[cfg(test)]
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
    fn links(&self, sites: &Sites) -> Result<(), SiteError> {
        for (body, disabled, (position, rotation)) in &self.body_entities {
            if !disabled && !(position && rotation) {
                return Err(SiteError::MissingPose(body));
            }
            let Ok((Some(site), None, _, _, Some(retained))) = self.bindings.get(body) else {
                return Err(SiteError::Binding(body));
            };
            if !sites.owns(*site) || retained.0 != Some(*site) {
                return Err(SiteError::Binding(body));
            }
        }
        // The native relationship list is unique. Check forward edges,
        // reverse edges and their counts in linear time, even for compounds.
        let mut forward = 0;
        for (e, attachment, (position, rotation)) in &self.participants {
            #[cfg(test)]
            if let Some(checks) = &self.checks {
                checks.participants.fetch_add(1, Ordering::Relaxed);
            }
            if !(position && rotation) {
                return Err(SiteError::MissingPose(e));
            }
            let Some(a) = sites.live.get(&e) else {
                return Err(match sites.error {
                    Some(SiteError::Capacity(id)) if id == e => SiteError::Capacity(id),
                    _ => SiteError::Binding(e),
                });
            };
            if !sites.owns(a.site)
                || resolve(&self.bindings, e, a.key, Membership::Current) != Some(*a)
            {
                return Err(SiteError::Binding(e));
            }
            if let Some(c) = attachment {
                if c.body != a.owner || !self.attached.contains(c.body) {
                    return Err(SiteError::Binding(e));
                }
                forward += 1;
            } else if self.bodies.contains(e) {
                return Err(SiteError::Binding(e));
            }
        }
        let mut reverse = 0;
        for (owner, list) in &self.attached {
            for e in list.iter() {
                if let Ok((_, attachment, _)) = self.participants.get(e) {
                    if !attachment.is_some_and(|c| c.body == owner) {
                        return Err(SiteError::Binding(e));
                    }
                    reverse += 1;
                }
            }
        }
        if forward != reverse {
            return Err(SiteError::Attachment);
        }
        Ok(())
    }

    fn valid(&self, sites: &Sites, space: &Space) -> bool {
        let Some(site) = space.id else { return true };
        // The live admissions and native slots must agree in both
        // directions, including keys still pending from the solver.
        #[cfg(test)]
        let checks = self.lookups(sites, space);
        let mut residents = 0;
        self.enabled.contains(site.root)
            && sites.live.values().filter(|a| a.site == site).all(|a| {
                residents += 1;
                #[cfg(test)]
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
                #[cfg(test)]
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
                #[cfg(test)]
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
    marker: PhantomData<&'s ()>,
    sites: ResMut<'w, Sites>,
    #[cfg(test)]
    authority: Authority<'w, 's>,
}

pub(crate) struct Batch<'a> {
    sites: &'a mut Sites,
    ready: [bool; 2],
}

impl<'w> Writes<'w, '_> {
    pub(crate) fn begin(self, after_collection: bool) -> Batch<'w> {
        let sites = self.sites.into_inner();
        let ready = sites.spaces.each_ref().map(|space| {
            #[cfg(test)]
            if !sites.installed && !self.authority.valid(sites, space) {
                return false;
            }
            space.id.is_some() && !(after_collection && space.retry)
        });
        for (space, valid) in sites.spaces.iter_mut().zip(ready) {
            // A refused step still advances LastPhysicsTick. Refresh all
            // bounds in this space on its next valid pre-step pass.
            space.retry |= !valid && space.id.is_some();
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
                s.published = true;
            }
        }
    }
}

impl Sites {
    pub(crate) fn sweep(&self, body: Entity) -> Option<&ColliderTrees> {
        let (site, _) = self.owners.get(&body)?;
        self.spaces
            .iter()
            .find(|s| s.id == Some(*site))
            .map(|s| &s.trees)
    }

    #[cfg(test)]
    pub(crate) fn check_entry(&self, site: Site, tree: &ColliderTree) {
        assert!(self.spaces.iter().any(|s| s.id == Some(site)
            && s.trees.iter_trees().any(|t| core::ptr::eq(t,tree))));
    }

    pub(crate) fn collect(&self, mut f: impl FnMut(&ColliderTrees, &MovedProxies)) {
        for s in &self.spaces {
            if s.id.is_some() && !s.retry {
                f(&s.trees, &s.moves);
            }
        }
    }
}

use crate::dynamics::joints::{EntityConstraint, joint_graph::JointGraph};
type EnabledJoints<'w, 's, T> = Query<'w, 's, (Entity, &'static T), Without<JointDisabled>>;

#[derive(SystemParam)]
pub(super) struct Preflight<'w, 's> {
    authority: Authority<'w, 's>,
    graph: Res<'w, ContactGraph>,
    joints: Res<'w, JointGraph>,
    fixed: EnabledJoints<'w, 's, FixedJoint>,
    distance: EnabledJoints<'w, 's, DistanceJoint>,
    prismatic: EnabledJoints<'w, 's, PrismaticJoint>,
    revolute: EnabledJoints<'w, 's, RevoluteJoint>,
    #[cfg(feature = "3d")]
    spherical: EnabledJoints<'w, 's, SphericalJoint>,
    settings: Option<Res<'w, ColliderTreeOptimization>>,
    maintenance: Option<Res<'w, maintenance::Jobs>>,
}

impl Preflight<'_, '_> {
    fn check(&self, sites: &Sites) -> Result<(), SiteError> {
        let auth = &self.authority;
        let bound = |e: Entity| auth.bindings.get(e).ok()?.4?.0;
        if self.maintenance.is_some() {
            maintenance::check_settings(self.settings.as_deref().unwrap());
            #[cfg(test)]
            if let Some(checks) = &auth.checks {
                checks.complete.fetch_add(1, Ordering::Relaxed);
            }
            auth.links(sites)?;
            for space in &sites.spaces {
                let Some(site) = space.id else { continue };
                if space
                    .inputs
                    .iter()
                    .any(|input| input.revision >= u64::MAX - 1)
                {
                    return Err(SiteError::Exhausted);
                }
                if !auth.enabled.contains(site.root) {
                    return Err(SiteError::InvalidRoot);
                }
                if !auth.valid(sites, space)
                    || !maintenance::supported(
                        &space.trees,
                        sites.limit(),
                        #[cfg(test)]
                        auth.lookups(sites, space),
                    )
                {
                    return Err(SiteError::Publication(site));
                }
            }
            // The graph refresh runs in First, after this gate. Inspect both
            // retained edges and the actual enabled constraint components.
            let agree = |[a, b]: [Entity; 2]| {
                auth.bodies.contains(a)
                    && auth.bodies.contains(b)
                    && bound(a).is_some_and(|s| bound(b) == Some(s))
            };
            let mut checked = 0;
            macro_rules! check_joints {
                ($field:ident) => {
                    for (e, joint) in &self.$field {
                        checked += 1;
                        let endpoints = joint.entities();
                        if !agree(endpoints)
                            || !self.joints.bodies_of(e).is_some_and(|old| {
                                agree(old) && bound(old[0]) == bound(endpoints[0])
                            })
                        {
                            return Err(SiteError::Joint(e));
                        }
                    }
                };
            }
            check_joints!(fixed);
            check_joints!(distance);
            check_joints!(prismatic);
            check_joints!(revolute);
            #[cfg(feature = "3d")]
            check_joints!(spherical);
            // Reject unrecognized constraint types and orphaned graph entries.
            if checked != self.joints.graph().edge_count() {
                return Err(SiteError::Attachment);
            }
        } else if sites.installed {
            return Err(SiteError::Unavailable);
        }
        #[cfg(test)]
        let mut paired = [false; 2];
        for pair in self
            .graph
            .active_pairs()
            .iter()
            .chain(self.graph.sleeping_pairs())
        {
            let (Some(a), Some(b)) = (
                sites.live.get(&pair.collider1),
                sites.live.get(&pair.collider2),
            ) else {
                return Err(SiteError::Contact);
            };
            let Some(_i) = sites.spaces.iter().position(|s| s.id == Some(a.site)) else {
                return Err(SiteError::Contact);
            };
            if a.site != b.site
                || pair
                    .body1
                    .is_some_and(|e| e != a.owner || bound(e) != Some(a.site))
                || pair
                    .body2
                    .is_some_and(|e| e != b.owner || bound(e) != Some(b.site))
            {
                return Err(SiteError::Contact);
            }
            #[cfg(test)]
            {
                paired[_i] = true;
            }
        }
        #[cfg(test)]
        if self.maintenance.is_none()
            && sites
                .spaces
                .iter()
                .zip(paired)
                .any(|(space, paired)| paired && !auth.valid(sites, space))
        {
            return Err(SiteError::Contact);
        }
        Ok(())
    }
}

// Publish refusal outside the read-only condition, before physics time advances.
pub(super) fn close_spatial_reads(mut sites: ResMut<Sites>, validation: Preflight) {
    sites.awaiting_refit = true;
    sites.error = validation.check(&sites).err();
    sites.validated = sites.error.is_none();
    if sites.error.is_some() {
        for s in &mut sites.spaces {
            s.retry = s.id.is_some();
        }
    }
}

pub(super) fn may_advance(sites: Res<Sites>) -> bool {
    sites.validated && sites.error.is_none()
}

#[derive(SystemParam)]
pub(crate) struct Selection<'w, 's> {
    // Require exactly one backing resource. A failed fetch propagates
    // through nested parameters, including Option<MoveAndSlide>.
    storage: Single<
        'w,
        's,
        AnyOf<(&'static ColliderTrees, &'static Sites)>,
        With<bevy::ecs::resource::IsResource>,
    >,
    index: Local<'s, Option<usize>>,
    #[cfg(test)]
    checks: Option<Res<'w, Checks>>,
}

impl Selection<'_, '_> {
    pub(crate) fn routed(&self) -> bool {
        self.storage.1.is_some()
    }

    fn enter(&mut self, site: Site) -> Result<(), SiteError> {
        #[cfg(test)]
        if let Some(c) = &self.checks {
            c.selections.fetch_add(1, Ordering::Relaxed);
        }
        let i = self
            .storage
            .1
            .ok_or(SiteError::Unavailable)?
            .published(site)?;
        *self.index = Some(i);
        Ok(())
    }

    fn leave(&mut self) {
        *self.index = None;
    }

    fn space(&self) -> &Space {
        &self.storage.1.expect("site mode required").spaces[self
            .index
            .expect("unqualified spatial query in a routed step")]
    }

    pub(crate) fn trees(&self) -> &ColliderTrees {
        self.storage.0.unwrap_or_else(|| &self.space().trees)
    }

    #[cfg(test)]
    pub(crate) fn visit(&self, tree: &ColliderTree) {
        if !self.routed() {
            return;
        }
        let space = self.space();
        assert!(space.trees.iter_trees().any(|t| core::ptr::eq(t, tree)));
        space.visits.fetch_add(1, Ordering::Relaxed);
    }

    fn proxy(&self, entity: Entity) -> Option<(Key, &ColliderTreeProxy, Aabb)> {
        let space = self.space();
        let a = self.storage.1.unwrap().live.get(&entity)?;
        if Some(a.site) != space.id {
            return None;
        }
        let tree = space.trees.tree_for_type(a.key.tree_type());
        let p = tree
            .get_proxy(a.key.id())
            .filter(|p| p.collider == entity)?;
        Some((a.key, p, tree.get_proxy_aabb(a.key.id())?))
    }
}

#[cfg(test)]
#[derive(Resource, Default)]
pub(crate) struct Sweeps(pub Vec<(Entity, [usize; 4], Option<(Entity, Entity)>, f32)>);

// The exclusive borrow cannot escape the callback. Reset even on unwind.
struct Scope<'a, T>(&'a mut T, fn(&mut T));
impl<T> Drop for Scope<'_, T> {
    fn drop(&mut self) {
        (self.1)(self.0);
    }
}

impl MoveAndSlide<'_, '_> {
    /// Runs a complete slide, including nested spatial requests, in one site.
    pub fn at_site<T>(&mut self, site: Site, run: impl FnOnce(&Self) -> T) -> Result<T, SiteError> {
        self.spatial_query.selection.enter(site)?;
        let scoped = Scope(self, |m| m.spatial_query.selection.leave());
        Ok(run(scoped.0))
    }
}

impl SpatialQuery<'_, '_> {
    /// Borrows this query for one published site. The callback only runs
    /// when service is available. A local miss is returned inside Ok.
    pub fn at_site<T>(&mut self, site: Site, run: impl FnOnce(&Self) -> T) -> Result<T, SiteError> {
        self.selection.enter(site)?;
        let scoped = Scope(self, |q| q.selection.leave());
        Ok(run(scoped.0))
    }

    /// Inside [Self::at_site], looks up a full entity and its enclosing
    /// native leaf. A local key alone never authorizes a lookup.
    /// Panics outside a qualified callback.
    pub fn site_proxy(&self, entity: Entity) -> Option<(Key, &ColliderTreeProxy, Aabb)> {
        self.selection.proxy(entity)
    }

    /// Inside [Self::at_site], traverses native local trees, shrinking the
    /// distance limit after each hit. The callback receives the local key,
    /// proxy and current limit. Return infinity for a rejected proxy.
    /// Panics outside a qualified callback.
    pub fn site_ray_closest(
        &self,
        ray: Ray,
        mut limit: f32,
        mut test: impl FnMut(Key, &ColliderTreeProxy, f32) -> f32,
    ) -> Option<(Key, f32)> {
        let route = &self.selection;
        let trees = &route.space().trees;
        let mut closest = None;
        for kind in Kind::ALL {
            let tree = trees.tree_for_type(kind);
            #[cfg(test)]
            route.visit(tree);
            if let Some((id, d)) = tree.ray_traverse_closest(ray, limit, |id| {
                let d = test(Key::new(id, kind), tree.get_proxy(id).unwrap(), limit);
                if d < limit {
                    limit = d;
                }
                d
            }) {
                limit = d;
                closest = Some((Key::new(id, kind), d));
            }
        }
        closest
    }
}
