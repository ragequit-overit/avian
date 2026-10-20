use super::*;
use bevy::time::TimeUpdateStrategy;
use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

fn app() -> App {
    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        TransformPlugin,
        PhysicsPlugins::default(),
        bevy::asset::AssetPlugin::default(),
        #[cfg(feature = "collider-from-mesh")]
        bevy::mesh::MeshPlugin,
        #[cfg(feature = "bevy_scene")]
        bevy::scene::ScenePlugin,
    ))
    .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
        1. / 64.,
    )));
    app.finish();
    app
}

fn explicit() -> impl Bundle {
    (
        Mass(5.),
        CenterOfMass::default(),
        AngularInertia::from_shape(&Collider::capsule(0.5, 1.), 5.),
        NoAutoMass,
        NoAutoCenterOfMass,
        NoAutoAngularInertia,
    )
}

fn body(app: &mut App) -> Entity {
    app.world_mut()
        .spawn((RigidBody::Dynamic, Transform::default(), explicit()))
        .id()
}

fn publish(app: &mut App) {
    // Use the production fixed mass-publication boundary, without advancing the solver.
    app.world_mut().run_schedule(FixedPostUpdate);
}

fn mass(app: &App, entity: Entity) -> f32 {
    app.world().get::<ComputedMass>(entity).unwrap().value() as f32
}

fn contribution(app: &App, entity: Entity) -> ColliderMassProperties {
    *app.world().get::<ColliderMassProperties>(entity).unwrap()
}

#[derive(Component, Clone)]
struct CountingCollider {
    shape: Collider,
    calls: Arc<AtomicUsize>,
}

impl ComputeMassProperties for CountingCollider {
    fn mass(&self, density: f32) -> f32 {
        self.shape.mass(density)
    }
    #[cfg(feature = "2d")]
    fn center_of_mass(&self) -> Vec2 {
        self.shape.center_of_mass()
    }
    #[cfg(feature = "3d")]
    fn center_of_mass(&self) -> Vec3 {
        self.shape.center_of_mass()
    }
    #[cfg(feature = "2d")]
    fn unit_angular_inertia(&self) -> f32 {
        self.shape.unit_angular_inertia()
    }
    #[cfg(feature = "3d")]
    fn unit_principal_angular_inertia(&self) -> Vec3 {
        self.shape.unit_principal_angular_inertia()
    }
    fn mass_properties(&self, density: f32) -> MassProperties {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.shape.mass_properties(density)
    }
}

impl AnyCollider for CountingCollider {
    type Context = ();
    fn aabb_with_context(
        &self,
        position: Vector,
        rotation: impl Into<Rotation>,
        context: AabbContext<()>,
    ) -> ColliderAabb {
        self.shape.aabb_with_context(position, rotation, context)
    }
    fn contact_manifolds_with_context(
        &self,
        other: &Self,
        position1: Vector,
        rotation1: impl Into<Rotation>,
        position2: Vector,
        rotation2: impl Into<Rotation>,
        prediction: Scalar,
        manifolds: &mut Vec<ContactManifold>,
        context: ContactManifoldContext<()>,
    ) {
        self.shape.contact_manifolds_with_context(
            &other.shape,
            position1,
            rotation1,
            position2,
            rotation2,
            prediction,
            manifolds,
            context,
        );
    }
}
impl ScalableCollider for CountingCollider {
    fn scale(&self) -> Vector {
        self.shape.scale()
    }
    fn set_scale(&mut self, scale: Vector, detail: u32) {
        self.shape.set_scale(scale, detail);
    }
}

#[test]
fn mass_opt_out_never_calls_shape_mass_through_automatic_lifecycle() {
    let calls = Arc::new(AtomicUsize::new(0));
    let collider = CountingCollider {
        shape: Collider::capsule(0.5, 1.),
        calls: calls.clone(),
    };
    let mut app = App::new();
    app.init_schedule(PhysicsSchedule)
        .init_schedule(SubstepSchedule)
        .add_plugins((
            MassPropertyPlugin::new(FixedPostUpdate),
            ColliderHierarchyPlugin,
            ColliderTransformPlugin::default(),
            ColliderBackendPlugin::<CountingCollider>::default(),
        ));
    let root = body(&mut app);
    let child = app
        .world_mut()
        .spawn((
            ColliderMassPropertiesDisabled,
            Transform::default(),
            ChildOf(root),
        ))
        .id();
    // A real deferred same-bundle insertion must skip the insertion hook's calculation.
    app.world_mut()
        .commands()
        .entity(child)
        .insert((collider.clone(), ColliderMassPropertiesDisabled));
    app.world_mut().commands().spawn((
        collider.clone(),
        ColliderMassPropertiesDisabled,
        Transform::default(),
        ChildOf(root),
    ));
    app.world_mut().flush();
    publish(&mut app);
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    assert_eq!(contribution(&app, child), ColliderMassProperties::ZERO);
    let tick = app
        .world()
        .entity(child)
        .get_ref::<ColliderMassProperties>()
        .unwrap()
        .last_changed();
    publish(&mut app);
    assert_eq!(
        app.world()
            .entity(child)
            .get_ref::<ColliderMassProperties>()
            .unwrap()
            .last_changed(),
        tick
    );
    app.world_mut()
        .entity_mut(child)
        .insert((collider.clone(), ColliderDensity(7.), Sensor));
    app.world_mut().get_mut::<Transform>(child).unwrap().scale = Vec3::splat(2.);
    publish(&mut app);
    app.world_mut().entity_mut(child).remove::<Sensor>();
    publish(&mut app);
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    app.world_mut().entity_mut(child).insert(Sensor);
    app.world_mut()
        .entity_mut(child)
        .remove::<(Sensor, ColliderMassPropertiesDisabled)>();
    publish(&mut app);
    assert_eq!(
        calls.load(Ordering::Relaxed),
        1,
        "one restored calculation despite two removal events"
    );
    assert!(contribution(&app, child).mass > 0.);
    // Zero density retains ordinary calculation semantics when the marker is absent.
    let before = calls.load(Ordering::Relaxed);
    app.world_mut()
        .entity_mut(child)
        .insert(ColliderDensity::ZERO);
    publish(&mut app);
    assert!(calls.load(Ordering::Relaxed) > before);
    assert_eq!(contribution(&app, child), ColliderMassProperties::ZERO);
    // Direct explicit APIs are deliberately unaffected.
    let before = calls.load(Ordering::Relaxed);
    assert!(ColliderMassProperties::from_shape(&collider, 1.).mass > 0.);
    assert_eq!(calls.load(Ordering::Relaxed), before + 1);
    app.world_mut()
        .entity_mut(child)
        .insert(ColliderMassPropertiesDisabled);
    app.world_mut()
        .entity_mut(child)
        .remove::<CountingCollider>();
    publish(&mut app);
    app.world_mut()
        .entity_mut(child)
        .remove::<ColliderMassPropertiesDisabled>();
    publish(&mut app);
    app.world_mut().despawn(child);
    publish(&mut app);
}

#[test]
fn mass_opt_out_real_transitions_use_current_geometry_density_and_scale() {
    for reverse in [false, true] {
        let mut app = app();
        app.insert_resource(Gravity::ZERO);
        let root = body(&mut app);
        let child = app
            .world_mut()
            .spawn((
                Collider::capsule(0.5, 1.),
                Transform::default(),
                ChildOf(root),
            ))
            .id();
        publish(&mut app);
        assert!(contribution(&app, child).mass > 0.);
        app.world_mut()
            .entity_mut(child)
            .insert(ColliderMassPropertiesDisabled);
        assert_eq!(contribution(&app, child), ColliderMassProperties::ZERO);
        app.world_mut()
            .entity_mut(child)
            .insert((Collider::capsule(1., 2.), ColliderDensity(3.)));
        app.world_mut()
            .get_mut::<Collider>(child)
            .unwrap()
            .set_scale(Vector::splat(2.), 10);
        app.world_mut().get_mut::<Transform>(child).unwrap().scale = Vec3::splat(2.);
        publish(&mut app);
        assert_eq!(contribution(&app, child), ColliderMassProperties::ZERO);
        assert_eq!(mass(&app, root), 5.);
        assert_eq!(
            app.world().get::<Collider>(child).unwrap().scale(),
            Vector::splat(2.)
        );
        let expected =
            ColliderMassProperties::from_shape(app.world().get::<Collider>(child).unwrap(), 3.);
        app.world_mut()
            .entity_mut(child)
            .remove::<ColliderMassPropertiesDisabled>();
        publish(&mut app);
        assert_eq!(contribution(&app, child), expected);
        if reverse {
            app.world_mut().entity_mut(child).insert(Sensor);
            publish(&mut app);
            app.world_mut()
                .entity_mut(child)
                .insert(ColliderMassPropertiesDisabled);
        } else {
            app.world_mut()
                .entity_mut(child)
                .insert(ColliderMassPropertiesDisabled);
            publish(&mut app);
            app.world_mut().entity_mut(child).insert(Sensor);
        }
        publish(&mut app);
        if reverse {
            app.world_mut()
                .entity_mut(child)
                .remove::<ColliderMassPropertiesDisabled>();
            publish(&mut app);
            assert_eq!(contribution(&app, child), ColliderMassProperties::ZERO);
            app.world_mut().entity_mut(child).remove::<Sensor>();
        } else {
            app.world_mut().entity_mut(child).remove::<Sensor>();
            publish(&mut app);
            assert_eq!(contribution(&app, child), ColliderMassProperties::ZERO);
            app.world_mut()
                .entity_mut(child)
                .remove::<ColliderMassPropertiesDisabled>();
        }
        publish(&mut app);
        assert_eq!(contribution(&app, child), expected);
        // Deferred remove/reinsert must use the final policy rather than a stale removal event.
        let mut commands = app.world_mut().commands();
        commands
            .entity(child)
            .insert(ColliderMassPropertiesDisabled)
            .remove::<ColliderMassPropertiesDisabled>()
            .insert(ColliderMassPropertiesDisabled);
        app.world_mut().flush();
        publish(&mut app);
        assert_eq!(contribution(&app, child), ColliderMassProperties::ZERO);
        app.world_mut().entity_mut(child).remove::<Collider>();
        app.world_mut()
            .entity_mut(child)
            .remove::<ColliderMassPropertiesDisabled>();
        publish(&mut app);
        assert_eq!(mass(&app, root), 5.);
    }
}

#[test]
fn mass_opt_out_removal_survives_updates_without_physics() {
    for with_sensor in [false, true] {
        let mut app = app();
        app.insert_resource(Gravity::ZERO)
            .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::ZERO));
        let parent = app
            .world_mut()
            .spawn((RigidBody::Dynamic, Transform::default(), Mass(5.)))
            .id();
        let child = app
            .world_mut()
            .spawn((
                Collider::capsule(0.5, 1.),
                Transform::default(),
                ChildOf(parent),
                ColliderMassPropertiesDisabled,
            ))
            .id();
        if with_sensor {
            app.world_mut().entity_mut(child).insert(Sensor);
        }
        app.update();
        publish(&mut app);
        app.update();
        publish(&mut app);
        let expected =
            ColliderMassProperties::from_shape(app.world().get::<Collider>(child).unwrap(), 1.);
        assert!(expected.mass > 0.);
        assert_eq!(contribution(&app, child), ColliderMassProperties::ZERO);
        assert_eq!(mass(&app, parent), 5.);
        app.world_mut()
            .entity_mut(child)
            .remove::<(ColliderMassPropertiesDisabled, Sensor)>();

        // App updates age out removal messages while the fixed physics schedule is idle.
        let elapsed = app.world().resource::<Time<Fixed>>().elapsed();
        for _ in 0..4 {
            app.update();
        }
        assert_eq!(app.world().resource::<Time<Fixed>>().elapsed(), elapsed);
        assert_eq!(
            app.world()
                .removed::<ColliderMassPropertiesDisabled>()
                .count(),
            0
        );
        assert_eq!(contribution(&app, child), ColliderMassProperties::ZERO);
        assert_eq!(mass(&app, parent), 5.);

        publish(&mut app);
        assert_eq!(contribution(&app, child), expected);
        assert!((mass(&app, parent) - (5. + expected.mass)).abs() < 1e-4);
    }
}

#[test]
fn mass_opt_out_is_local_and_mixed_children_retire_and_reassign() {
    let mut app = app();
    app.insert_resource(Gravity::ZERO);
    let a = app
        .world_mut()
        .spawn((
            RigidBody::Dynamic,
            Transform::default(),
            Mass(5.),
            ColliderMassPropertiesDisabled,
        ))
        .id();
    let b = app
        .world_mut()
        .spawn((RigidBody::Dynamic, Transform::default(), Mass(7.)))
        .id();
    let ordinary = app
        .world_mut()
        .spawn((Collider::capsule(0.5, 1.), Transform::default(), ChildOf(a)))
        .id();
    let disabled = app
        .world_mut()
        .spawn((
            Collider::capsule(0.5, 1.),
            Transform::default(),
            ChildOf(a),
            ColliderMassPropertiesDisabled,
        ))
        .id();
    publish(&mut app);
    let added = contribution(&app, ordinary).mass;
    assert!(added > 0.);
    assert!((mass(&app, a) - (5. + added)).abs() < 1e-4);
    app.world_mut()
        .entity_mut(ordinary)
        .insert(ColliderMassPropertiesDisabled);
    publish(&mut app);
    assert_eq!(mass(&app, a), 5.);
    app.world_mut()
        .entity_mut(ordinary)
        .remove::<ColliderMassPropertiesDisabled>();
    app.world_mut().entity_mut(ordinary).insert(ChildOf(b));
    publish(&mut app);
    assert_eq!(app.world().get::<ColliderOf>(ordinary).unwrap().body, b);
    assert_eq!(mass(&app, a), 5.);
    assert!((mass(&app, b) - (7. + added)).abs() < 1e-4);
    app.world_mut().despawn(ordinary);
    app.world_mut().despawn(disabled);
    publish(&mut app);
    assert!((mass(&app, b) - 7.).abs() < 1e-5);
}

#[derive(Resource, Default)]
struct RayEvidence(Option<Entity>);
#[derive(Resource)]
struct ContactEvidence {
    ground: Entity,
    moving: Entity,
    observed: bool,
}
fn observe_contacts(mut evidence: ResMut<ContactEvidence>, collisions: Collisions) {
    evidence.observed |= collisions.contains(evidence.ground, evidence.moving);
}
fn ray(mut evidence: ResMut<RayEvidence>, spatial: SpatialQuery) {
    evidence.0 = spatial
        .cast_ray(
            Vector::Y * 4.,
            Dir::NEG_Y,
            10.,
            true,
            &SpatialQueryFilter::default(),
        )
        .map(|hit| hit.entity);
}

#[test]
fn mass_opt_out_scaled_solid_retains_contacts_queries_and_explicit_body_properties() {
    let mut app = app();
    let ground = app
        .world_mut()
        .spawn((
            RigidBody::Static,
            Collider::capsule(4., 0.5),
            Transform::from_xyz(0., -7., 0.).with_scale(Vec3::splat(1.5)),
            ColliderMassPropertiesDisabled,
            Friction::new(0.7),
            Restitution::new(0.),
        ))
        .id();
    let moving = app
        .world_mut()
        .spawn((
            RigidBody::Dynamic,
            Collider::capsule(0.5, 1.),
            Transform::from_xyz(0., 3., 0.),
            ColliderMassPropertiesDisabled,
            explicit(),
        ))
        .id();
    app.init_resource::<RayEvidence>()
        .insert_resource(ContactEvidence {
            ground,
            moving,
            observed: false,
        })
        .add_systems(PostUpdate, ray)
        .add_systems(
            FixedPostUpdate,
            observe_contacts.after(PhysicsSystems::StepSimulation),
        );
    for _ in 0..240 {
        app.update();
    }
    assert!(
        app.world().resource::<ContactEvidence>().observed,
        "real solid response must establish a contact"
    );
    assert!(app.world().get::<Position>(moving).unwrap().y > -1.);
    assert!(app.world().get::<LinearVelocity>(moving).unwrap().y.abs() < 0.1);
    assert_eq!(mass(&app, moving), 5.);
    assert_eq!(app.world().get::<Mass>(moving).unwrap().0, 5.);
    assert_eq!(
        app.world().get::<ComputedCenterOfMass>(moving).unwrap().0,
        Vector::ZERO
    );
    assert_eq!(contribution(&app, moving), ColliderMassProperties::ZERO);
    #[cfg(feature = "2d")]
    assert!(
        (app.world()
            .get::<ComputedAngularInertia>(moving)
            .unwrap()
            .value()
            - app.world().get::<AngularInertia>(moving).unwrap().0 as Scalar)
            .abs()
            < 1e-5
    );
    #[cfg(feature = "3d")]
    {
        let actual = app
            .world()
            .get::<ComputedAngularInertia>(moving)
            .unwrap()
            .value();
        let expected = app.world().get::<AngularInertia>(moving).unwrap();
        let expected = ComputedAngularInertia::new_with_local_frame(
            expected.principal.adjust_precision(),
            expected.local_frame.adjust_precision(),
        )
        .value();
        approx::assert_relative_eq!(actual, expected, epsilon = 1e-5);
    }
    assert!(
        matches!(app.world().resource::<RayEvidence>().0,Some(entity) if entity==moving || entity==ground)
    );
    assert_eq!(
        app.world()
            .get::<Friction>(ground)
            .unwrap()
            .dynamic_coefficient,
        0.7
    );
    assert_eq!(
        app.world().get::<Collider>(ground).unwrap().scale(),
        Vector::splat(1.5)
    );
}
