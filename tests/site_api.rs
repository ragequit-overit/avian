use super::avian::{
    collider_tree::{
        ColliderTreeProxyFlags as Flags, ColliderTreeProxyKey as Key, ColliderTrees, OwnedBy, Site,
        SiteCastStatus, SiteError,
    },
    collision::collider::EnlargedAabb,
    math::{RVector, Real},
    prelude::*,
};
use super::{Dir, Ray, Rot, Vector, ball, slab};
use bevy::{
    ecs::{entity_disabling::Disabled, system::RunSystemOnce},
    prelude::*,
    time::TimeUpdateStrategy,
};
use core::time::Duration;
fn base() -> App {
    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        TransformPlugin,
        bevy::asset::AssetPlugin::default(),
        bevy::mesh::MeshPlugin,
        #[cfg(feature = "bevy_scene")]
        bevy::scene::ScenePlugin,
    ))
    .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f32(
        1. / 64.,
    )))
    .insert_resource(Time::<Fixed>::from_hz(64.));
    app
}

fn start(sites: bool) -> App {
    let mut app = base();
    if sites {
        app.add_plugins(PhysicsPlugins::default().with_sites());
    } else {
        app.add_plugins(PhysicsPlugins::default());
    }
    app.insert_resource(Gravity::ZERO);
    app.finish();
    assert_eq!(app.world().contains_resource::<ColliderTrees>(), !sites);
    assert!(
        app.is_plugin_added::<BvhBroadPhasePlugin>()
            && app.is_plugin_added::<NarrowPhasePlugin<Collider>>()
            && app.is_plugin_added::<SpatialQueryPlugin>()
            && app.is_plugin_added::<CcdPlugin>()
    );
    app.update();
    app
}

fn open(w: &mut World) -> Site {
    let root = w.spawn_empty().id();
    Site::open(w, root).unwrap()
}

fn spawn(w: &mut World, site: Option<Site>, bundle: impl Bundle) -> Entity {
    let e = match site {
        Some(site) => w.spawn((site, bundle)).id(),
        None => w.spawn(bundle).id(),
    };
    w.flush();
    e
}
fn wall(w: &mut World, site: Option<Site>, face: Real, h: f32) -> Entity {
    spawn(
        w,
        site,
        (
            RigidBody::Static,
            Position(RVector::X * (face + 0.0625)),
            slab(h),
            CollisionLayers::from_bits(2, 1),
            Friction::ZERO,
            Restitution::ZERO,
        ),
    )
}
fn mover(w: &mut World, site: Option<Site>, fast: bool) -> Entity {
    spawn(
        w,
        site,
        (
            RigidBody::Dynamic,
            Position(RVector::X * if fast { -1. } else { -0.5 } + RVector::Y * 0.75),
            LinearVelocity(Vector::X * if fast { 128. } else { 2. }),
            ball(),
            CollisionLayers::from_bits(1, 2),
            Friction::ZERO,
            Restitution::ZERO,
            Mass(1.),
            NoAutoMass,
            SleepingDisabled,
        ),
    )
}
fn eye(w: &mut World, site: Option<Site>) -> Entity {
    spawn(
        w,
        site,
        (
            RayCaster::new(RVector::ZERO, Dir::X).with_max_hits(1),
            ShapeCaster::new(ball(), RVector::ZERO, Rot::IDENTITY, Dir::X).with_max_hits(1),
        ),
    )
}
fn hits(w: &World, e: Entity, expected: Option<Entity>) {
    assert_eq!(
        w.get::<RayHits>(e)
            .unwrap()
            .iter()
            .map(|h| h.entity)
            .collect::<Vec<_>>(),
        expected.as_slice()
    );
    assert_eq!(
        w.get::<ShapeHits>(e)
            .unwrap()
            .iter()
            .map(|h| h.entity)
            .collect::<Vec<_>>(),
        expected.as_slice()
    );
}

#[derive(Debug, PartialEq)]
struct Frame {
    position: RVector,
    velocity: Vector,
    net: f32,
    contact: Vector,
    absolute: f32,
    edges: Vec<(usize, bool)>,
}

fn frame(w: &World, body: Entity, walls: &[Entity], before: f32) -> Frame {
    shape_frame(w, body, body, walls, before)
}

fn shape_frame(w: &World, body: Entity, shape: Entity, walls: &[Entity], before: f32) -> Frame {
    assert_eq!(w.get::<ComputedMass>(body).unwrap().value(), 1.);
    let velocity = w.get::<LinearVelocity>(body).unwrap().0;
    let mut frame = Frame {
        position: w.get::<Position>(body).unwrap().0,
        velocity,
        net: velocity.x - before,
        contact: Vector::ZERO,
        absolute: 0.,
        edges: vec![],
    };
    for p in w.resource::<ContactGraph>().contact_pairs_with(shape) {
        let owner = |e| Some(if e == shape { body } else { e });
        assert_eq!((p.body1, p.body2), (owner(p.collider1), owner(p.collider2)));
        let first = p.collider1 == shape;
        let other = if first { p.collider2 } else { p.collider1 };
        frame.edges.push((
            walls.iter().position(|&e| e == other).unwrap(),
            p.is_touching(),
        ));
        frame.contact += if first { -1. } else { 1. } * p.total_normal_impulse();
        frame.absolute += p
            .manifolds
            .iter()
            .flat_map(|m| &m.points)
            .map(|p| p.normal_impulse.abs())
            .sum::<f32>();
    }
    frame
}

fn trace(routed: bool, order: &[usize], fast: bool, far: bool) -> [Vec<Frame>; 2] {
    let mut app = start(routed);
    let w = app.world_mut();
    let mut walls = [Entity::PLACEHOLDER; 2];
    let mut balls = walls;
    for &i in order {
        let site = routed.then(|| open(w));
        if i == 0 || far {
            walls[i] = wall(
                w,
                site,
                i as Real * if fast { 0.5 } else { 0.125 },
                if fast { 2. } else { 0.125 },
            );
        }
        balls[i] = mover(w, site, fast);
    }
    let mut traces = [vec![], vec![]];
    for step in 1..=if fast { 2 } else { 20 } {
        let w = app.world_mut();
        if !fast && [6, 8].contains(&step) {
            for &i in order {
                *w.get_mut::<Collider>(walls[i]).unwrap() = slab(1.);
            }
        }
        let before = balls.map(|e| w.get::<LinearVelocity>(e).map(|v| v.x));
        app.update();
        let w = app.world();
        assert_eq!(Site::error(w), (!routed).then_some(SiteError::Unavailable));
        for &i in order {
            let body = balls[i];
            traces[i].push(frame(w, body, &walls, before[i].unwrap()));
        }
    }
    traces
}

#[test]
fn isolated_shared_and_qualified_walls() {
    for (fast, far) in [(false, true), (true, true), (true, false)] {
        let [a, _] = trace(false, &[0], fast, far);
        let [_, b] = trace(false, &[1], fast, far);
        let [_, wrong] = trace(false, &[0, 1], fast, far);
        assert_eq!(
            wrong[if fast { 1 } else { 12 }],
            a[if fast { 1 } else { 12 }]
        );
        assert_ne!(wrong, b);
        let controls = [a, b];
        for (i, role) in controls.iter().enumerate() {
            if fast {
                let t = (role[0].position.x + 1.) / 2.;
                let clamped = i == 0 || far;
                let expected = if i == 0 {
                    0.44
                } else if far {
                    0.69
                } else {
                    1.
                };
                assert!((t - expected).abs() < 0.01, "{t}");
                assert!(role[0].edges.is_empty());
                assert_eq!((role[0].net, role[0].absolute), (0., 0.));
                if clamped {
                    assert_eq!(role[1].edges, [(i, true)]);
                    assert_eq!(role[1].net, -128.);
                    assert!(role[1].contact.x < -128.);
                } else {
                    assert!((t - 1.).abs() < 0.000001);
                    assert_eq!(role[1].net, 0.);
                }
            } else {
                let stop = 12 + 4 * i;
                assert_eq!(role.iter().position(|f| f.velocity.x == 0.), Some(stop));
                assert_eq!(role[stop].net, -2.);
                assert_eq!(role[stop].edges, [(i, true)]);
                assert_eq!(role[stop].contact, Vector::NEG_X * role[stop].absolute);
            }
        }
        for order in [[0, 1], [1, 0]] {
            assert_eq!(trace(true, &order, fast, far), controls);
        }
    }
}

fn read(w: &mut World, site: Site) -> Result<Option<Entity>, SiteError> {
    w.run_system_once(move |mut q: SpatialQuery| {
        q.at_site(site, |q| {
            q.cast_ray(RVector::ZERO, Dir::X, 4., true, &default())
                .map(|h| h.entity)
        })
    })
    .unwrap()
}

#[test]
fn qualified_reads_reuse_and_unwind() {
    let mut app = start(true);
    let w = app.world_mut();
    let root = w.spawn_empty().id();
    let a = Site::open(w, root).unwrap();
    assert_eq!(Site::open(w, root), Err(SiteError::Duplicate));
    let b = open(w);
    let third = w.spawn_empty().id();
    assert_eq!(Site::open(w, third), Err(SiteError::Full));
    w.despawn(third);
    assert_eq!(Site::open(w, third), Err(SiteError::InvalidRoot));
    let left = wall(w, Some(a), 2., 1.);
    let right = wall(w, Some(b), 1., 1.);
    let caster = eye(w, Some(a));
    let key = *w.get::<Key>(left).unwrap();
    assert_eq!(w.get::<Key>(right), Some(&key));
    assert!(read(w, a).is_err());
    assert_eq!(a.close(w), Err(SiteError::Occupied));
    app.update();
    let w = app.world_mut();
    hits(w, caster, Some(left));
    assert_eq!(w.get::<SiteCastStatus>(caster).unwrap().result(), Ok(a));
    w.run_system_once(move |mut m: MoveAndSlide| {
        m.at_site(a, |m| {
            let q = &m.spatial_query;
            assert!(q.site_proxy(right).is_none());
            let (actual, p, leaf) = q.site_proxy(left).unwrap();
            assert_eq!((actual, p.body, p.collider), (key, Some(left), left));
            assert!(!p.is_sensor());
            assert_eq!(p.layers, CollisionLayers::from_bits(2, 1));
            assert!(leaf.min.x <= 2. && leaf.max.x >= 2.125);
            assert_eq!(
                q.site_ray_closest(Ray::new(Vector::ZERO, Dir::X), 4., |id, p, limit| {
                    assert_eq!(limit, 4.);
                    assert_eq!((p.collider, id), (left, key));
                    2.
                }),
                Some((key, 2.))
            );
            let filter = SpatialQueryFilter::default().with_excluded_entities([left]);
            assert!(
                q.cast_ray(RVector::ZERO, Dir::X, 4., true, &filter)
                    .is_none()
            );
            let result = m.move_and_slide(
                &ball(),
                RVector::ZERO,
                Rot::IDENTITY,
                Vector::X * 4.,
                Duration::from_secs(1),
                &default(),
                &default(),
                |hit| {
                    assert_eq!(hit.entity, left);
                    MoveAndSlideHitResponse::Accept
                },
            );
            assert!(result.position.x > 1. && result.position.x < 2.);
        })
        .unwrap();
        use std::panic::{AssertUnwindSafe, catch_unwind};
        let q = &mut m.spatial_query;
        assert!(catch_unwind(AssertUnwindSafe(|| q.at_site(a, |_| panic!("callback")))).is_err());
        assert!(
            catch_unwind(AssertUnwindSafe(|| q.cast_ray(
                RVector::ZERO,
                Dir::X,
                4.,
                true,
                &default()
            )))
            .is_err()
        );
        assert_eq!(
            q.at_site(b, |q| q
                .cast_ray(RVector::ZERO, Dir::X, 4., true, &default())
                .unwrap()
                .entity),
            Ok(right)
        );
    })
    .unwrap();
    w.despawn(left);
    w.flush();
    app.update();
    let w = app.world_mut();
    assert_eq!(read(w, a), Ok(None));
    hits(w, caster, None);
    assert_eq!(w.get::<SiteCastStatus>(caster).unwrap().result(), Ok(a));
    w.despawn(caster);
    w.flush();
    a.close(w).unwrap();
    let fresh = Site::open(w, root).unwrap();
    assert_ne!(a, fresh);
    assert_eq!(a.close(w), Err(SiteError::Stale));
    assert_eq!(read(w, a), Err(SiteError::Stale));
    assert_eq!(read(w, b), Ok(Some(right)));
    app.update();
    assert_eq!(read(app.world_mut(), fresh), Ok(None));
    let mut other = start(true);
    open(other.world_mut());
    assert_eq!(read(other.world_mut(), a), Err(SiteError::Stale));
}

#[test]
fn staged_child_and_sensor() {
    let mut app = start(true);
    let w = app.world_mut();
    let a = open(w);
    let b = open(w);
    let owner = spawn(w, Some(a), RigidBody::Static);
    let staging = spawn(w, Some(b), Transform::default());
    let child = spawn(w, None, (OwnedBy(owner), ChildOf(staging), ball()));
    let sensor = spawn(w, Some(b), (ball(), Sensor));
    assert!(w.get::<Key>(child).unwrap().is_standalone());
    assert_eq!(w.get::<Key>(child), w.get::<Key>(sensor));
    w.entity_mut(child).insert(ChildOf(owner));
    w.flush();
    assert_eq!(w.get::<ColliderOf>(child).unwrap().body, owner);
    app.update();
    let w = app.world_mut();
    w.run_system_once(move |mut q: SpatialQuery| {
        q.at_site(a, |q| {
            let (key, p, _) = q.site_proxy(child).unwrap();
            assert!(key.is_static());
            assert_eq!(p.body, Some(owner));
            assert!(q.site_proxy(sensor).is_none());
        })
        .unwrap();
        q.at_site(b, |q| {
            let (key, p, _) = q.site_proxy(sensor).unwrap();
            assert!(key.is_standalone() && p.is_sensor() && p.body.is_none());
        })
        .unwrap();
    })
    .unwrap();
    let missing = spawn(w, None, (ChildOf(owner), ball()));
    app.update();
    assert_eq!(Site::error(app.world()), Some(SiteError::Binding(missing)));
}

#[test]
fn missing_grants_retag_and_repair() {
    for invalid_mover in [true, false] {
        let mut app = start(true);
        let w = app.world_mut();
        let a = open(w);
        let b = open(w);
        let caster = eye(w, Some(a));
        let far = wall(w, Some(a), 3., 2.);
        app.update();
        let w = app.world_mut();
        hits(w, caster, Some(far));
        let body = mover(w, (!invalid_mover).then_some(a), true);
        let target = wall(w, invalid_mover.then_some(a), 0.5, 2.);
        let invalid = if invalid_mover { body } else { target };
        assert_eq!(w.get::<Key>(invalid), Some(&Key::PLACEHOLDER));
        let time = w.resource::<Time<Physics>>().elapsed();
        app.update();
        let w = app.world_mut();
        assert_eq!(Site::error(w), Some(SiteError::Binding(invalid)));
        assert_eq!(w.resource::<Time<Physics>>().elapsed(), time);
        assert_eq!(w.get::<Position>(body).unwrap().x, -1.);
        hits(w, caster, None);
        assert!(w.get::<SiteCastStatus>(caster).unwrap().result().is_err());
        w.entity_mut(invalid).insert((a, ColliderDisabled));
        w.flush();
        w.entity_mut(invalid).remove::<ColliderDisabled>();
        w.flush();
        assert!(read(w, a).is_err());
        app.update();
        let w = app.world_mut();
        assert!(Site::error(w).is_none());
        hits(w, caster, Some(target));
        assert_eq!(read(w, a), Ok(Some(target)));
        let time = w.resource::<Time<Physics>>().elapsed();
        w.entity_mut(target).insert(b);
        assert!(read(w, a).is_err() && read(w, b).is_err());
        app.update();
        let w = app.world_mut();
        assert_eq!(w.resource::<Time<Physics>>().elapsed(), time);
        hits(w, caster, None);
        w.entity_mut(target).insert(a);
        assert!(read(w, a).is_err());
        app.update();
        assert_eq!(read(app.world_mut(), a), Ok(Some(target)));
    }
}

#[test]
fn changed_joint_is_checked_before_graph_refresh() {
    let mut app = start(true);
    let w = app.world_mut();
    let a = open(w);
    let b = open(w);
    let [one, two, other] = [a, a, b].map(|site| {
        spawn(
            w,
            Some(site),
            (RigidBody::Dynamic, ball(), SleepingDisabled),
        )
    });
    let joint = spawn(w, None, (FixedJoint::new(one, two), JointCollisionDisabled));
    app.update();
    let w = app.world_mut();
    assert!(w.resource::<ContactGraph>().active_pairs().is_empty());
    let time = w.resource::<Time<Physics>>().elapsed();
    w.get_mut::<FixedJoint>(joint).unwrap().body2 = other;
    app.update();
    let w = app.world_mut();
    assert_eq!(Site::error(w), Some(SiteError::Joint(joint)));
    assert_eq!(w.resource::<Time<Physics>>().elapsed(), time);
    assert_eq!(
        w.resource::<JointGraph>().bodies_of(joint),
        Some([one, two])
    );
    w.get_mut::<FixedJoint>(joint).unwrap().body2 = two;
    app.update();
    assert!(app.world().resource::<Time<Physics>>().elapsed() > time);
    assert_eq!(Site::error(app.world()), None);
}

#[test]
fn ordinary_access_and_startup_refusals() {
    let mut app = start(false);
    let w = app.world_mut();
    let target = wall(w, None, 2., 1.);
    w.run_system_once(
        move |q: SpatialQuery,
              _bodies: Query<(&mut LinearVelocity, &mut RigidBodyColliders)>,
              _keys: Query<&mut Key>| {
            assert_eq!(
                q.cast_ray(RVector::ZERO, Dir::X, 4., true, &default())
                    .unwrap()
                    .entity,
                target
            );
        },
    )
    .unwrap();
    assert!(std::panic::catch_unwind(|| PhysicsPlugins::new(PostUpdate).with_sites()).is_err());
    assert!(
        std::panic::catch_unwind(|| {
            base()
                .add_plugins(PhysicsPlugins::default())
                .add_plugins(PhysicsPlugins::default().with_sites());
        })
        .is_err()
    );
    assert!(
        std::panic::catch_unwind(|| {
            base()
                .add_plugins(PhysicsPlugins::default().with_sites())
                .insert_resource(ColliderTreeOptimization {
                    use_compute_task: false,
                    ..default()
                })
                .finish();
        })
        .is_err()
    );
    #[cfg(feature = "debug-plugin")]
    assert!(
        std::panic::catch_unwind(|| {
            base()
                .add_plugins((PhysicsPlugins::default().with_sites(), PhysicsDebugPlugin))
                .finish();
        })
        .is_err()
    );
    #[cfg(feature = "bevy_picking")]
    assert!(
        std::panic::catch_unwind(|| {
            base()
                .add_plugins((PhysicsPlugins::default().with_sites(), PhysicsPickingPlugin))
                .finish();
        })
        .is_err()
    );
}

#[derive(PartialEq, Debug)]
struct Search {
    hit: Option<(usize, f32)>,
    shape: Option<f32>,
    slide: (RVector, Vector),
}

fn search(routed: bool, order: &[usize], role: usize, empty: bool) -> Search {
    let mut app = start(routed);
    let w = app.world_mut();
    let mut sites = [None; 2];
    let mut walls = [Entity::PLACEHOLDER; 2];
    for &i in order {
        sites[i] = routed.then(|| open(w));
        if !empty || role != i {
            walls[i] = wall(w, sites[i], 1. + i as Real, 1.);
        }
    }
    let site = sites[role];
    let caster = eye(w, site);
    app.update();
    let w = app.world_mut();
    let result = w
        .run_system_once(move |mut m: MoveAndSlide| {
            let run = |m: &MoveAndSlide| {
                let q = &m.spatial_query;
                let hit = q.cast_ray(RVector::ZERO, Dir::X, 4., true, &default());
                let shape = q.cast_shape(
                    &ball(),
                    RVector::ZERO,
                    Rot::IDENTITY,
                    Dir::X,
                    &ShapeCastConfig::from_max_distance(4.),
                    &default(),
                );
                assert_eq!(
                    shape.as_ref().map(|h| h.entity),
                    hit.as_ref().map(|h| h.entity)
                );
                let slide = m.move_and_slide(
                    &ball(),
                    RVector::ZERO,
                    Rot::IDENTITY,
                    Vector::X * 4.,
                    Duration::from_secs(1),
                    &default(),
                    &default(),
                    |h| {
                        assert_eq!(h.entity, hit.as_ref().unwrap().entity);
                        MoveAndSlideHitResponse::Accept
                    },
                );
                Search {
                    hit: hit.map(|h| {
                        (
                            walls.iter().position(|&e| e == h.entity).unwrap(),
                            h.distance,
                        )
                    }),
                    shape: shape.map(|h| h.distance),
                    slide: (slide.position, slide.projected_velocity),
                }
            };
            match site {
                Some(site) => m.at_site(site, run).unwrap(),
                None => run(&m),
            }
        })
        .unwrap();
    hits(w, caster, result.hit.map(|(i, _)| walls[i]));
    assert_eq!(
        w.get::<ShapeHits>(caster)
            .unwrap()
            .first()
            .map(|h| h.distance),
        result.shape
    );
    result
}

#[test]
fn scheduled_and_immediate_searches_match_isolation() {
    for empty in [false, true] {
        for role in [0, 1] {
            let expected = search(false, &[role], role, empty);
            assert_eq!(expected.hit, (!empty).then_some((role, 1. + role as f32)));
            for order in [[0, 1], [1, 0]] {
                assert_eq!(search(true, &order, role, empty), expected);
            }
        }
    }
    assert_eq!(
        search(false, &[0, 1], 1, false),
        search(false, &[0], 0, false)
    );
}

#[derive(bevy::ecs::system::SystemParam)]
struct Reject<'w, 's>(Query<'w, 's, &'static Site>);
impl CollisionHooks for Reject<'_, '_> {
    fn filter_pairs(&self, a: Entity, b: Entity, _: &mut Commands) -> bool {
        assert_eq!(self.0.get(a).unwrap(), self.0.get(b).unwrap());
        false
    }
}

#[test]
fn custom_hooks_and_caster_ownership() {
    let mut app = base();
    app.add_plugins(
        PhysicsPlugins::default()
            .with_collision_hooks::<Reject>()
            .with_sites(),
    );
    app.finish();
    assert!(app.is_plugin_added::<BvhBroadPhasePlugin<Reject>>());
    assert!(app.is_plugin_added::<NarrowPhasePlugin<Collider, Reject>>());
    app.update();
    let w = app.world_mut();
    let [a, b] = [open(w), open(w)];
    let mut pairs = vec![];
    for site in [a, b] {
        let target = wall(w, Some(site), 1., 2.);
        let body = spawn(
            w,
            Some(site),
            (
                RigidBody::Dynamic,
                Position(RVector::X),
                ball(),
                ActiveCollisionHooks::FILTER_PAIRS,
            ),
        );
        pairs.push((body, target));
    }
    let caster = eye(w, Some(a));
    app.update();
    let w = app.world_mut();
    hits(w, caster, Some(pairs[0].0));
    for (body, target) in pairs {
        assert!(!w.resource::<ContactGraph>().contains(body, target));
    }
    w.entity_mut(caster).insert(b);
    app.update();
    let w = app.world_mut();
    hits(w, caster, None);
    assert_eq!(
        w.get::<SiteCastStatus>(caster).unwrap().result(),
        Err(SiteError::Binding(caster))
    );
}

fn reenable<M: Component + Default>(grow: bool) {
    let mut app = start(true);
    let w = app.world_mut();
    let a = open(w);
    let b = open(w);
    let target = wall(w, Some(a), 0., 0.125);
    let peer = wall(w, Some(b), 0., 0.125);
    assert_eq!(w.get::<Key>(target), w.get::<Key>(peer));
    app.update();
    let w = app.world_mut();
    let original = *w.get::<ColliderAabb>(target).unwrap();
    let prior = w.resource::<Time<Physics>>().elapsed();
    w.entity_mut(target).insert(M::default());
    w.flush();
    assert_eq!(w.get::<Key>(target), Some(&Key::PLACEHOLDER));
    if grow {
        *w.get_mut::<Collider>(target).unwrap() = slab(2.);
    } else {
        w.get_mut::<Position>(target).unwrap().0.x += 8.;
    }
    app.update();
    let w = app.world_mut();
    let time = w.resource::<Time<Physics>>().elapsed();
    assert_eq!(time - prior, Duration::from_secs_f32(1. / 64.));
    assert_eq!(read(w, a), Ok(None));
    w.entity_mut(target).remove::<M>();
    w.flush();
    assert!(read(w, a).is_err());
    let bullet = grow.then(|| mover(w, Some(a), true));
    app.update();
    let w = app.world_mut();
    assert_eq!(
        w.resource::<Time<Physics>>().elapsed() - time,
        Duration::from_secs_f32(1. / 64.)
    );
    assert_eq!(Site::error(w), None);
    let tight = *w.get::<ColliderAabb>(target).unwrap();
    let enlarged = w.get::<EnlargedAabb>(target).unwrap().get();
    let (leaf, hit) = w
        .run_system_once(move |mut q: SpatialQuery| {
            q.at_site(a, |q| {
                let (_, _, leaf) = q.site_proxy(target).unwrap();
                let origin = if grow {
                    -RVector::X * 2. + RVector::Y * 0.75
                } else {
                    RVector::X * 6.
                };
                let filter = SpatialQueryFilter::default().with_excluded_entities(bullet);
                (
                    leaf,
                    q.cast_ray(origin, Dir::X, 4., true, &filter)
                        .map(|h| h.entity),
                )
            })
            .unwrap()
        })
        .unwrap();
    assert_eq!(read(w, b), Ok(Some(peer)));
    assert_eq!(w.get::<Key>(target), w.get::<Key>(peer));
    assert_eq!(w.get::<ColliderAabb>(peer), Some(&original));
    assert!(enlarged.contains(&tight));
    assert!(
        leaf.min.x <= enlarged.min.x
            && leaf.max.x >= enlarged.max.x
            && leaf.min.y <= enlarged.min.y
            && leaf.max.y >= enlarged.max.y
    );
    assert_eq!(
        hit,
        Some(target),
        "tight={tight:?} enlarged={enlarged:?} leaf={leaf:?}"
    );
    if let Some(e) = bullet {
        assert!(tight.min.y <= -2. && tight.max.y >= 2.);
        let [control, _] = trace(false, &[0], true, true);
        let first = frame(w, e, &[target], 128.);
        assert_eq!(first, control[0]);
        app.update();
        assert_eq!(
            frame(app.world(), e, &[target], first.velocity.x),
            control[1]
        );
    } else {
        assert!(tight.min.x > 7. && leaf.min.x > 7.);
        assert_eq!(read(w, a), Ok(None));
    }
}

#[test]
fn reenabled_shape_sweep() {
    reenable::<ColliderDisabled>(true);
    reenable::<Disabled>(true);
}

#[test]
fn reenabled_static_pose() {
    reenable::<ColliderDisabled>(false);
    reenable::<Disabled>(false);
}

#[test]
fn optional_spatial_parameters() {
    fn inspect(w: &mut World, site: Option<Site>) -> (bool, bool) {
        w.run_system_once(move |q: Option<SpatialQuery>, m: Option<MoveAndSlide>| {
            let available = (q.is_some(), m.is_some());
            if let (Some(mut q), Some(mut m)) = (q, m) {
                let cast = |q: &SpatialQuery| {
                    q.cast_ray(RVector::ZERO, Dir::X, 4., true, &default())
                        .is_some()
                };
                if let Some(a) = site {
                    assert!(q.at_site(a, cast).unwrap());
                    assert!(m.at_site(a, |m| cast(&m.spatial_query)).unwrap());
                } else {
                    assert!(cast(&q) && cast(&m.spatial_query));
                }
            }
            available
        })
        .unwrap()
    }
    let mut empty = World::new();
    empty.init_resource::<PhysicsLengthUnit>();
    assert_eq!(inspect(&mut empty, None), (false, false));
    for routed in [false, true] {
        let mut app = start(routed);
        let w = app.world_mut();
        let site = routed.then(|| open(w));
        wall(w, site, 2., 1.);
        app.update();
        assert_eq!(inspect(app.world_mut(), site), (true, true));
    }
}

#[test]
fn body_marker_republication() {
    let mut app = start(true);
    let w = app.world_mut();
    let a = open(w);
    let b = open(w);
    let body = wall(w, Some(a), 2., 1.);
    let peer = wall(w, Some(b), 2., 1.);
    let children = [0, 1].map(|_| spawn(w, None, (OwnedBy(body), ChildOf(body), ball())));
    let check_flags = move |w: &mut World, disabled: bool| {
        w.run_system_once(move |mut q: SpatialQuery| {
            q.at_site(a, |q| {
                for e in [body, children[0], children[1]] {
                    let (_, p, _) = q.site_proxy(e).unwrap();
                    assert_eq!(p.body, Some(body));
                    assert_eq!(p.flags.contains(Flags::BODY_DISABLED), disabled);
                }
            })
            .unwrap()
        })
        .unwrap();
    };
    app.update();
    check_flags(app.world_mut(), false);
    for disabled in [true, false] {
        let w = app.world_mut();
        let time = w.resource::<Time<Physics>>().elapsed();
        if disabled {
            w.entity_mut(body).insert(RigidBodyDisabled);
        } else {
            w.entity_mut(body).remove::<RigidBodyDisabled>();
        }
        w.flush();
        assert!(read(w, a).is_err());
        app.update();
        let w = app.world_mut();
        assert_eq!(Site::error(w), Some(SiteError::Publication(a)));
        assert_eq!(w.resource::<Time<Physics>>().elapsed(), time);
        assert!(read(w, a).is_err() && read(w, b).is_err());
        let refresh = |w: &mut World, e| {
            let shape = w.get::<Collider>(e).unwrap().clone();
            w.entity_mut(e).insert(shape);
            w.flush();
        };
        refresh(w, body);
        refresh(w, children[0]);
        app.update();
        let w = app.world_mut();
        assert_eq!(Site::error(w), Some(SiteError::Publication(a)));
        assert_eq!(w.resource::<Time<Physics>>().elapsed(), time);
        assert!(read(w, a).is_err() && read(w, b).is_err());
        refresh(w, children[1]);
        assert!(read(w, a).is_err());
        app.update();
        let w = app.world_mut();
        assert_eq!(Site::error(w), None);
        assert!(w.resource::<Time<Physics>>().elapsed() > time);
        assert_eq!(read(w, b), Ok(Some(peer)));
        check_flags(w, disabled);
    }
}

#[test]
fn retained_body_binding() {
    let mut app = start(true);
    let w = app.world_mut();
    let a = open(w);
    let b = open(w);
    let body = spawn(w, Some(a), RigidBody::Static);
    let disabled = spawn(w, Some(a), (RigidBody::Static, Disabled));
    app.update();
    let w = app.world_mut();
    let time = w.resource::<Time<Physics>>().elapsed();
    w.entity_mut(body).insert(b);
    w.entity_mut(disabled).insert(b);
    w.flush();
    assert_eq!(a.close(w), Err(SiteError::Occupied));
    let child = spawn(w, None, (OwnedBy(body), ChildOf(body), ball()));
    assert_eq!(w.get::<Key>(child), Some(&Key::PLACEHOLDER));
    app.update();
    let w = app.world_mut();
    assert_eq!(Site::error(w), Some(SiteError::Binding(body)));
    assert_eq!(w.resource::<Time<Physics>>().elapsed(), time);
    w.entity_mut(body).insert(a);
    w.entity_mut(disabled).insert(a);
    w.entity_mut(child).insert(ball());
    w.flush();
    app.update();
    let w = app.world_mut();
    assert_eq!(Site::error(w), None);
    assert_eq!(read(w, a), Ok(Some(child)));
    assert_eq!(read(w, b), Ok(None));
    w.despawn(body);
    w.flush();
    w.entity_mut(disabled).remove::<Site>();
    assert_eq!(a.close(w), Err(SiteError::Occupied));
    w.entity_mut(disabled).remove::<RigidBody>();
    w.flush();
    a.close(w).unwrap();
}

#[derive(Clone, Copy, Debug)]
enum PoseLoss {
    Wall,
    Body,
    Child,
}

fn refused_read(w: &mut World, site: Site, reason: SiteError) {
    w.run_system_once(move |mut q: SpatialQuery| {
        assert_eq!(
            q.at_site::<()>(site, |_| panic!("refused read ran")),
            Err(reason)
        );
    })
    .unwrap();
}

fn pose_loss<P: Component + Copy>(loss: PoseLoss) {
    let mut app = start(true);
    let w = app.world_mut();
    let a = open(w);
    let b = open(w);
    let target = wall(w, Some(a), 0.5, 2.);
    let peer = wall(w, Some(b), 0., 2.);
    let caster = eye(w, Some(a));
    let (body, shape) = if matches!(loss, PoseLoss::Wall) {
        let e = mover(w, Some(a), true);
        (e, e)
    } else {
        let body = spawn(
            w,
            Some(a),
            (
                RigidBody::Dynamic,
                Position(-RVector::X + RVector::Y * 0.75),
                Mass(1.),
                NoAutoMass,
                SleepingDisabled,
                Friction::ZERO,
                Restitution::ZERO,
            ),
        );
        let child = spawn(
            w,
            None,
            (
                OwnedBy(body),
                ChildOf(body),
                ball(),
                CollisionLayers::from_bits(1, 2),
                Friction::ZERO,
                Restitution::ZERO,
            ),
        );
        assert!(w.get::<Collider>(body).is_none());
        assert_eq!(w.get::<ColliderOf>(child).unwrap().body, body);
        (body, child)
    };
    w.get_mut::<LinearVelocity>(body).unwrap().0 = Vector::ZERO;
    app.update();
    let w = app.world_mut();
    assert_eq!(w.get::<Key>(target), w.get::<Key>(peer));
    assert_eq!(read(w, a), Ok(Some(target)));
    assert_eq!(read(w, b), Ok(Some(peer)));
    hits(w, caster, Some(target));
    assert_eq!(w.get::<SiteCastStatus>(caster).unwrap().result(), Ok(a));
    assert!(
        w.resource::<ContactGraph>()
            .contact_pairs_with(shape)
            .next()
            .is_none()
    );
    let time = w.resource::<Time<Physics>>().elapsed();
    let entity = match loss {
        PoseLoss::Wall => target,
        PoseLoss::Body => body,
        PoseLoss::Child => shape,
    };
    let saved = *w.get::<P>(entity).unwrap();
    w.entity_mut(entity).remove::<P>();
    w.flush();
    // Observe the structural edit before touching the mover.
    refused_read(w, a, SiteError::Unavailable);
    assert_eq!(read(w, b), Ok(Some(peer)));
    w.get_mut::<LinearVelocity>(body).unwrap().0 = Vector::X * 128.;
    app.update();
    let w = app.world_mut();
    assert!(w.get::<P>(entity).is_none());
    let reason = SiteError::MissingPose(entity);
    assert_eq!(Site::error(w), Some(reason));
    assert_eq!(w.resource::<Time<Physics>>().elapsed(), time);
    // When the body lost Position its only child still has a world pose.
    let pos = w
        .get::<Position>(body)
        .or_else(|| w.get::<Position>(shape))
        .unwrap();
    assert_eq!(pos.0, -RVector::X + RVector::Y * 0.75);
    assert_eq!(w.get::<LinearVelocity>(body).unwrap().0, Vector::X * 128.);
    hits(w, caster, None);
    assert_eq!(
        w.get::<SiteCastStatus>(caster).unwrap().result(),
        Err(reason)
    );
    refused_read(w, a, reason);
    refused_read(w, b, reason);
    w.entity_mut(entity).insert(saved);
    w.flush();
    refused_read(w, a, reason);
    app.update();
    let w = app.world_mut();
    assert_eq!(Site::error(w), None);
    assert_eq!(
        w.resource::<Time<Physics>>().elapsed() - time,
        Duration::from_secs_f32(1. / 64.)
    );
    assert_eq!(read(w, a), Ok(Some(target)));
    assert_eq!(read(w, b), Ok(Some(peer)));
    hits(w, caster, Some(target));
    assert_eq!(w.get::<SiteCastStatus>(caster).unwrap().result(), Ok(a));
    let [_, control] = trace(false, &[1], true, true);
    let sample = |w: &World| shape_frame(w, body, shape, &[Entity::PLACEHOLDER, target], 128.);
    assert_eq!(sample(w), control[0]);
    app.update();
    assert_eq!(sample(app.world()), control[1]);
}

#[test]
fn pose_loss_wall_position() {
    pose_loss::<Position>(PoseLoss::Wall);
}
#[test]
fn pose_loss_wall_rotation() {
    pose_loss::<Rotation>(PoseLoss::Wall);
}
#[test]
fn pose_loss_body_position() {
    pose_loss::<Position>(PoseLoss::Body);
}
#[test]
fn pose_loss_body_rotation() {
    pose_loss::<Rotation>(PoseLoss::Body);
}
#[test]
fn pose_loss_child_position() {
    pose_loss::<Position>(PoseLoss::Child);
}
#[test]
fn pose_loss_child_rotation() {
    pose_loss::<Rotation>(PoseLoss::Child);
}

#[test]
fn pose_loss_standalone_and_disabled() {
    let mut app = start(true);
    let w = app.world_mut();
    let site = open(w);
    let standalone = spawn(w, Some(site), (Position(RVector::X * 2.), ball(), Sensor));
    let withdrawn = spawn(w, Some(site), (ball(), ColliderDisabled));
    let inactive = spawn(w, Some(site), (RigidBody::Static, Disabled));
    let paused = spawn(w, Some(site), (RigidBody::Static, RigidBodyDisabled));
    w.entity_mut(withdrawn).remove::<Position>();
    w.entity_mut(inactive).remove::<Rotation>();
    w.entity_mut(paused).remove::<Position>();
    w.flush();
    app.update();
    let w = app.world_mut();
    assert_eq!(Site::error(w), None);
    assert_eq!(read(w, site), Ok(Some(standalone)));
    let saved = *w.get::<Rotation>(standalone).unwrap();
    w.entity_mut(standalone).remove::<Rotation>();
    w.flush();
    assert_eq!(read(w, site), Err(SiteError::Unavailable));
    app.update();
    let w = app.world_mut();
    assert_eq!(Site::error(w), Some(SiteError::MissingPose(standalone)));
    w.entity_mut(standalone).insert(saved);
    w.flush();
    assert!(read(w, site).is_err());
    app.update();
    assert_eq!(read(app.world_mut(), site), Ok(Some(standalone)));
}
