//! Checked composition and lifetime operations.
use super::*;
use crate::collider_tree::ColliderTreeOptimizationPlugin;
use bevy::ecs::schedule::ScheduleLabel;

/// Failure to enroll, step, retire, or read a site.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SiteError {
    /// Site mode is absent or a refit is still required.
    Unavailable,
    /// The root must be a live enabled entity in this world.
    InvalidRoot,
    /// This root already has an open site.
    Duplicate,
    /// Both sites are in use.
    Full,
    /// The world has exhausted its occupancy counter.
    Exhausted,
    /// This occupancy is closed or belongs to another world.
    Stale,
    /// Participants or physics references remain.
    Occupied,
    /// Missing, contradictory or changed membership.
    Binding(Entity),
    /// An enabled collider or rigid body lacks Position or Rotation.
    MissingPose(Entity),
    /// A native relationship is incomplete.
    Attachment,
    /// A native tree reached its slot limit.
    Capacity(Entity),
    /// Published keys, metadata or bounds storage disagree.
    Publication(Site),
    /// An enabled joint has invalid endpoints.
    Joint(Entity),
    /// A retained pair lacks two local admissions.
    Contact,
}

/// Last scheduled cast grant. Check this alongside the caster's enabled
/// flag and hits after SpatialQuerySystems. An error means no search ran.
#[derive(Component, Debug)]
pub struct SiteCastStatus {
    result: Result<Site, SiteError>,
    binding: Option<(Site, Entity)>,
}

impl Default for SiteCastStatus {
    fn default() -> Self {
        Self {
            result: Err(SiteError::Unavailable),
            binding: None,
        }
    }
}

impl SiteCastStatus {
    /// Occupancy searched by the last enabled cast, or the reason for refusal.
    pub fn result(&self) -> Result<Site, SiteError> {
        self.result
    }
}

#[derive(Component)]
struct Root;

impl Sites {
    pub(super) fn published(&self, site: Site) -> Result<usize, SiteError> {
        let i = self
            .spaces
            .iter()
            .position(|s| s.id == Some(site))
            .ok_or(SiteError::Stale)?;
        if self.awaiting_refit || !self.spaces[i].published || self.spaces[i].retry {
            return Err(self.error.unwrap_or(SiteError::Unavailable));
        }
        Ok(i)
    }

    pub(super) fn owns(&self, site: Site) -> bool {
        self.spaces.iter().any(|s| s.id == Some(site))
    }
}

impl Site {
    /// Opens one of two independent local frames after plugin finish.
    /// The host owns the root and its coordinate system.
    pub fn open(world: &mut World, root: Entity) -> Result<Self, SiteError> {
        if world.get_entity(root).is_err() || world.get::<Disabled>(root).is_some() {
            return Err(SiteError::InvalidRoot);
        }
        let Some(mut sites) = world.get_resource_mut::<Sites>() else {
            return Err(SiteError::Unavailable);
        };
        if !sites.installed {
            return Err(SiteError::Unavailable);
        }
        if sites
            .spaces
            .iter()
            .any(|s| s.id.is_some_and(|id| id.root == root))
        {
            return Err(SiteError::Duplicate);
        }
        let i = sites
            .spaces
            .iter()
            .position(|s| s.id.is_none())
            .ok_or(SiteError::Full)?;
        if sites.generation == u64::MAX {
            return Err(SiteError::Exhausted);
        }
        let site = sites.occupy(i, root);
        world.entity_mut(root).insert(Root);
        Ok(site)
    }

    /// Retires an empty, quiescent frame. Despawn participants (including
    /// casters and disabled members) and flush first. Outstanding optimization
    /// tasks remain owned until polled and cannot publish into the replacement.
    pub fn close(self, world: &mut World) -> Result<(), SiteError> {
        let sites = world
            .get_resource::<Sites>()
            .ok_or(SiteError::Unavailable)?;
        let i = sites
            .spaces
            .iter()
            .position(|s| s.id == Some(self))
            .ok_or(SiteError::Stale)?;
        let graph = world.resource::<ContactGraph>();
        if sites.live.values().any(|a| a.site == self)
            || sites.spaces[i]
                .trees
                .iter_trees()
                .any(|t| !t.proxies.is_empty())
            || graph
                .active_pairs()
                .iter()
                .chain(graph.sleeping_pairs())
                .any(|p| {
                    [p.collider1, p.collider2]
                        .iter()
                        .any(|e| !sites.live.contains_key(e))
                })
            || world
                .resource::<JointGraph>()
                .graph()
                .all_edge_weights()
                .any(|j| {
                    [j.body1, j.body2]
                        .iter()
                        .any(|e| world.get::<BodySite>(*e).and_then(|b| b.0).is_none())
                })
            || world
                .resource::<crate::dynamics::solver::solver_body::SolverBodies>()
                .entities()
                .iter()
                .any(|e| world.get::<BodySite>(*e).and_then(|b| b.0).is_none())
            || world
                .query_filtered::<&BodySite, Allow<Disabled>>()
                .iter(world)
                .any(|body| body.0 == Some(self))
            || world
                .query_filtered::<&SiteCastStatus, Allow<Disabled>>()
                .iter(world)
                .any(|cast| cast.binding.is_some_and(|(id, _)| id == self))
            || world
                .query_filtered::<&Site, Allow<Disabled>>()
                .iter(world)
                .any(|id| *id == self)
        {
            return Err(SiteError::Occupied);
        }
        world.resource_mut::<Sites>().spaces[i] = Space::default();
        if let Ok(mut root) = world.get_entity_mut(self.root) {
            root.remove::<Root>();
        }
        Ok(())
    }

    /// Most recent rejected write or step. ECS edits are not rolled back.
    /// Restore the original binding and retry the refused native edit. For
    /// an unadmitted collider insert ColliderDisabled, flush, then remove it.
    /// Only the next successful refit reopens reads.
    ///
    /// For [SiteError::MissingPose], restore the missing Position or Rotation
    /// on the reported entity and flush before Prepare. Structural pose
    /// removal and insertion invalidate publication immediately. As with
    /// in-place edits, wait for the next successful refit before reading.
    ///
    /// For stale proxy metadata, reinsert the current Collider on **each**
    /// affected enabled collider and flush before Prepare. In particular,
    /// after adding or removing RigidBodyDisabled, refresh the body's own
    /// collider and every attached child listed in RigidBodyColliders.
    /// Native marker observers can still see the previous flag. A mismatch
    /// holds the shared step with [SiteError::Publication] until repaired.
    /// Use the same refresh after changing CollisionEventsEnabled or
    /// ActiveCollisionHooks, removing CollisionLayers, or editing layers
    /// through a mutable reference. The example on [PhysicsPlugins::with_sites]
    /// shows the host operation for a single collider.
    pub fn error(world: &World) -> Option<SiteError> {
        world
            .get_resource::<Sites>()
            .map_or(Some(SiteError::Unavailable), |s| s.error)
    }
}

struct SitePhysics<H>(f32, PhantomData<fn() -> H>);

impl PhysicsPlugins {
    /// Installs complete native parallel physics with two independent sites.
    /// Use this once at startup in place of adding the group separately.
    /// Requires the default collider, FixedPostUpdate, asynchronous optimization
    /// and the standard solver. Physics picking, debug rendering, extra collision
    /// backends, custom joints and manual PhysicsSchedule runs are unsupported.
    /// Raw ColliderTrees is absent. Unqualified spatial traversal panics.
    ///
    /// Bind each body, standalone collider and caster in its creating bundle.
    /// Use OwnedBy for children. Finish edits and deferred commands before
    /// PhysicsSystems::Prepare. Keep bindings, poses, geometry and settings
    /// stable through physics and readers (including collision hooks). After
    /// any in-place geometry or pose mutation wait for another successful
    /// step. The first supported read is after PhysicsSystems::Writeback of
    /// that step. Read caster output after SpatialQuerySystems. Each native
    /// tree admits 8192 slots including retained holes. No live transfers.
    /// Leave native keys, reverse lists, AABBs, grants and graph resources
    /// to Avian. Direct writes to those internals are unsupported. An edit
    /// through a mutable pose or shape reference has no lifecycle event
    /// and cannot be detected by a read. Do not read between such an edit
    /// and publication. Check [Site::error] after stepping. To repair an
    /// initially foreign joint, remove it and add a valid local joint.
    /// A failed step also closes queries in the unaffected site.
    ///
    /// # Panics
    ///
    /// Startup rejects an incompatible schedule, platform, plugin inventory
    /// or optimizer. Keep the optimization settings valid throughout use.
    ///
    /// ```no_run
    #[cfg_attr(
        feature = "2d",
        doc = "use avian2d::{collider_tree::Site, prelude::*};"
    )]
    #[cfg_attr(
        feature = "3d",
        doc = "use avian3d::{collider_tree::Site, prelude::*};"
    )]
    /// use bevy::prelude::*;
    /// fn install(app: &mut App) {
    ///     app.add_plugins(PhysicsPlugins::default().with_sites());
    ///     app.add_systems(FixedPostUpdate, inspect.after(PhysicsSystems::Writeback));
    ///     app.add_systems(Startup, |mut commands: Commands| {
    ///         commands.queue(|world: &mut World| {
    ///             let root = world.spawn_empty().id();
    ///             let site = Site::open(world, root).unwrap();
    ///             world.spawn((site, RigidBody::Static, Collider::default()));
    ///         });
    ///     });
    /// }
    /// fn republish(world: &mut World, entity: Entity) {
    ///     let shape = world.get::<Collider>(entity).unwrap().clone();
    ///     world.entity_mut(entity).insert(shape);
    ///     world.flush();
    /// }
    /// fn inspect(mut query: SpatialQuery, bodies: Query<(Entity, &Site)>) {
    ///     for (entity, &site) in &bodies {
    ///         match query.at_site(site, |q| q.site_proxy(entity).is_some()) {
    ///             Ok(true) => println!("local proxy found"),
    ///             Ok(false) => println!("local miss"),
    ///             Err(reason) => println!("read refused: {reason:?}"),
    ///         }
    ///     }
    /// }
    /// ```
    pub fn with_sites(self) -> impl Plugin {
        assert!(
            self.schedule == FixedPostUpdate.intern(),
            "sites require FixedPostUpdate"
        );
        SitePhysics::<()>(self.length_unit, PhantomData)
    }
}

impl<H: CollisionHooks + 'static> crate::PhysicsPluginsWithHooks<H>
where
    for<'w, 's> SystemParamItem<'w, 's, H>: CollisionHooks,
{
    /// As [PhysicsPlugins::with_sites], preserving the configured collision hooks.
    pub fn with_sites(self) -> impl Plugin {
        assert!(
            self.plugins.schedule == FixedPostUpdate.intern(),
            "sites require FixedPostUpdate"
        );
        SitePhysics::<H>(self.plugins.length_unit, PhantomData)
    }
}

impl<H: CollisionHooks + 'static> Plugin for SitePhysics<H>
where
    for<'w, 's> SystemParamItem<'w, 's, H>: CollisionHooks,
{
    fn build(&self, app: &mut App) {
        assert!(
            cfg!(all(
                feature = "parallel",
                not(target_arch = "wasm32"),
                not(target_os = "unknown")
            )),
            "sites require native parallel physics"
        );
        assert!(
            !app.is_plugin_added::<PhysicsSchedulePlugin>()
                && !app.is_plugin_added::<ColliderTreeOptimizationPlugin>()
                && !app.world().contains_resource::<ColliderTrees>()
                && !app.world().contains_resource::<Sites>(),
            "install sites before physics"
        );
        let world = app.world().id();
        app.insert_resource(Sites {
            world: Some(world),
            awaiting_refit: true,
            ..default()
        });
        register(app);
        let physics = PhysicsPlugins::default().with_length_unit(self.0);
        if core::any::TypeId::of::<H>() == core::any::TypeId::of::<()>() {
            app.add_plugins(physics);
        } else {
            app.add_plugins(physics.with_collision_hooks::<H>());
        }
    }

    fn finish(&self, app: &mut App) {
        #[cfg(feature = "debug-plugin")]
        assert!(
            !app.is_plugin_added::<PhysicsDebugPlugin>(),
            "unqualified debug BVH reader"
        );
        #[cfg(feature = "bevy_picking")]
        assert!(
            !app.is_plugin_added::<PhysicsPickingPlugin>(),
            "unqualified physics picking"
        );
        assert!(
            app.is_plugin_added::<PhysicsSchedulePlugin>()
                && app.is_plugin_added::<ColliderHierarchyPlugin>()
                && app.is_plugin_added::<ColliderBackendPlugin<Collider>>()
                && app.is_plugin_added::<ColliderTreePlugin<Collider>>()
                && app.is_plugin_added::<ColliderTreeUpdatePlugin<Collider>>()
                && app.is_plugin_added::<ColliderTreeOptimizationPlugin>()
                && app.is_plugin_added::<BvhBroadPhasePlugin<H>>()
                && app.is_plugin_added::<NarrowPhasePlugin<Collider, H>>()
                && app.is_plugin_added::<CcdPlugin>()
                && app.is_plugin_added::<JointPlugin>()
                && app.is_plugin_added::<SpatialQueryPlugin>()
                && app.world().contains_resource::<maintenance::Jobs>()
                && !app.world().contains_resource::<ColliderTrees>(),
            "incomplete site physics"
        );
        maintenance::check_settings(app.world().resource());
        app.world_mut().resource_mut::<Sites>().installed = true;
    }
}

type Changes = (
    Site,
    OwnedBy,
    (Collider, Position, Rotation),
    ColliderOf,
    RigidBodyColliders,
    RigidBody,
    Key,
    Disabled,
    ColliderDisabled,
    RigidBodyDisabled,
    CollisionLayers,
    Sensor,
    CollisionEventsEnabled,
    ActiveCollisionHooks,
    Root,
);
// Discard exposes the old tag, Insert the new one. Include the
// retained admission even if the attempted replacement cannot resolve.
fn invalidate(entity: Entity, sites: &mut Sites, bindings: &Bindings, has_collider: bool) {
    sites.validated = false;
    let retained = sites
        .live
        .get(&entity)
        .map(|a| a.site)
        .or_else(|| sites.owners.get(&entity).map(|a| a.0))
        .or_else(|| bindings.get(entity).ok()?.4?.0);
    let current = bindings.get(entity).ok().and_then(|(tag, owner, _, _, _)| {
        tag.copied()
            .or_else(|| bindings.get(owner?.0).ok()?.0.copied())
    });
    let unknown = has_collider && current.is_none_or(|site| !sites.owns(site));
    for space in &mut sites.spaces {
        let Some(id) = space.id else { continue };
        if id.root == entity
            || retained == Some(id)
            || (sites.installed && (current == Some(id) || unknown))
        {
            space.published = false;
        }
    }
}

type Shapes<'w, 's> = Query<'w, 's, (), (With<Collider>, Allow<Disabled>)>;

pub(super) fn register(app: &mut App) {
    app.register_required_components::<RigidBody, BodySite>()
        .register_required_components::<RayCaster, SiteCastStatus>()
        .register_required_components::<ShapeCaster, SiteCastStatus>()
        .add_observer(
            |e: On<Insert<Changes>>,
             mut sites: ResMut<Sites>,
             bindings: Bindings,
             shapes: Shapes| {
                invalidate(e.entity, &mut sites, &bindings, shapes.contains(e.entity))
            },
        )
        .add_observer(
            |e: On<Discard<Changes>>,
             mut sites: ResMut<Sites>,
             bindings: Bindings,
             shapes: Shapes| {
                invalidate(e.entity, &mut sites, &bindings, shapes.contains(e.entity))
            },
        )
        .add_observer(
            |e: On<Insert<(RigidBody, Site)>>,
             mut bodies: Query<
                (&Site, &mut BodySite),
                (With<RigidBody>, Without<OwnedBy>, Allow<Disabled>),
            >,
             mut sites: ResMut<Sites>| {
                if let Ok((site, mut retained)) = bodies.get_mut(e.entity)
                    && sites.owns(*site)
                    && *retained.0.get_or_insert(*site) != *site
                {
                    sites.refuse(e.entity);
                }
            },
        )
        .add_observer(
            |e: On<Add<SiteCastStatus>>,
             sites: Res<Sites>,
             bindings: Bindings,
             mut statuses: Query<&mut SiteCastStatus, Allow<Disabled>>| {
                if sites.installed
                    && let Some(a) =
                        resolve(&bindings, e.entity, Key::PLACEHOLDER, Membership::Current)
                    && sites.owns(a.site)
                {
                    statuses.get_mut(e.entity).unwrap().binding = Some((a.site, a.owner));
                }
            },
        )
        .add_observer(
            |e: On<Remove<RigidBody>>, mut bodies: Query<&mut BodySite, Allow<Disabled>>| {
                if let Ok(mut retained) = bodies.get_mut(e.entity) {
                    retained.0 = None;
                }
            },
        )
        // A successful step may have advanced LastPhysicsTick while this
        // collider was withdrawn. Recompute shape, margin and pose together
        // in the first native pre-collection pass, even after an in-place edit.
        .add_observer(
            |e: On<Remove<(Disabled, ColliderDisabled)>>,
             mut shapes: Query<&mut Collider, Allow<Disabled>>| {
                if let Ok(mut shape) = shapes.get_mut(e.entity) {
                    shape.set_changed();
                }
            },
        )
        .add_systems(
            FixedPostUpdate,
            (
                routing::close_spatial_reads
                    .after(PhysicsSystems::Prepare)
                    .before(PhysicsSystems::StepSimulation),
                grant_casters
                    .after(PhysicsSystems::Writeback)
                    .before(SpatialQuerySystems),
            ),
        )
        .configure_sets(
            FixedPostUpdate,
            PhysicsSystems::StepSimulation.run_if(routing::may_advance),
        );
}

fn grant_casters(
    mut casters: Query<(Entity, &mut SiteCastStatus)>,
    sites: Res<Sites>,
    bindings: Bindings,
    enabled: Query<Entity>,
    colliders: Query<(), With<Collider>>,
    #[cfg(test)] checks: Option<Res<routing::Checks>>,
) {
    for (entity, mut status) in &mut casters {
        #[cfg(test)]
        if let Some(c) = &checks {
            c.casters
                .fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        }
        let mut grant = || {
            let old = sites.live.get(&entity);
            let key = old.map_or(Key::PLACEHOLDER, |a| a.key);
            let a = resolve(&bindings, entity, key, Membership::Current)
                .ok_or(SiteError::Binding(entity))?;
            if (old.is_none() && colliders.contains(entity))
                || !enabled.contains(a.owner)
                || !sites.owner_agrees(&a)
                || old.is_some_and(|old| old != &a)
            {
                return Err(SiteError::Binding(entity));
            }
            sites.published(a.site)?;
            if *status.binding.get_or_insert((a.site, a.owner)) != (a.site, a.owner) {
                return Err(SiteError::Binding(entity));
            }
            Ok(a.site)
        };
        let result = grant();
        status.result = result;
    }
}
