use super::*;
use crate::math::Real;
use bevy::{ecs::system::RunSystemOnce, time::TimeUpdateStrategy};
use core::{sync::atomic::Ordering, time::Duration};

#[derive(Component)]
struct Reject;

#[derive(Resource, Default)]
struct Refused(Vec<(Entity, Entity)>);

#[derive(SystemParam)]
struct Hooks<'w, 's>(Query<'w, 's, (), With<Reject>>);

impl CollisionHooks for Hooks<'_, '_> {
    fn filter_pairs(&self, a: Entity, b: Entity, commands: &mut Commands) -> bool {
        if self.0.contains(a) || self.0.contains(b) {
            commands.queue(move |world: &mut World| world.resource_mut::<Refused>().0.push((a, b)));
            return false;
        }
        true
    }
}

fn step_app(routed: bool) -> (App, [Site; 2]) {
    assembled(routed, false, |_| {})
}

fn assembled(routed: bool, sweeps: bool, configure: impl FnOnce(&mut App)) -> (App, [Site; 2]) {
    let mut app = App::new();
    if !sweeps {
        app.insert_resource(routing::ClosedStep);
    } else {
        app.init_resource::<routing::Sweeps>();
    }
    app.init_resource::<Refused>();
    app.add_plugins((MinimalPlugins, TransformPlugin));
    let physics = PhysicsPlugins::default().with_collision_hooks::<Hooks>();
    if routed && sweeps {
        app.add_plugins(physics.with_sites());
    } else {
        if routed {
            app.init_resource::<Sites>();
            api::register(&mut app);
        }
        let group = physics.build();
        app.add_plugins(if sweeps {
            group
        } else {
            group.disable::<CcdPlugin>()
        });
    }
    app.add_plugins((
        bevy::asset::AssetPlugin::default(),
        #[cfg(feature = "collider-from-mesh")]
        bevy::mesh::MeshPlugin,
        #[cfg(feature = "bevy_scene")]
        bevy::scene::ScenePlugin,
    ))
    .insert_resource(Gravity::ZERO)
    .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f32(
        1. / 64.,
    )))
    .insert_resource(Time::<Fixed>::from_hz(64.));
    configure(&mut app);
    app.finish();
    assert_eq!(sweeps, app.is_plugin_added::<CcdPlugin>());
    assert_eq!(
        sweeps,
        app.is_plugin_added::<crate::collider_tree::ColliderTreeOptimizationPlugin>()
    );
    if routed && sweeps {
        assert!(app.world().contains_resource::<maintenance::Jobs>());
    }
    assert!(app.is_plugin_added::<BvhBroadPhasePlugin<Hooks>>());
    assert!(app.is_plugin_added::<NarrowPhasePlugin<Collider, Hooks>>());
    assert!(app.is_plugin_added::<SpatialQueryPlugin>());
    let ids = if routed {
        [0, 1].map(|i| {
            let root = app.world_mut().spawn_empty().id();
            if sweeps {
                Site::open(app.world_mut(), root).unwrap()
            } else {
                app.world_mut().resource_mut::<Sites>().occupy(i, root)
            }
        })
    } else {
        [Site {
            world: None,
            root: Entity::PLACEHOLDER,
            generation: 0,
        }; 2]
    };
    app.update();
    (app, ids)
}

fn xy(x: Real, y: Real) -> RVector {
    RVector::X * x + RVector::Y * y
}

fn ball() -> Collider {
    #[cfg(feature = "2d")]
    return Collider::circle(0.125);
    #[cfg(feature = "3d")]
    return Collider::sphere(0.125);
}

fn slab(half_height: f32) -> Collider {
    #[cfg(feature = "2d")]
    return Collider::rectangle(0.125, half_height * 2.);
    #[cfg(feature = "3d")]
    return Collider::cuboid(0.125, half_height * 2., 2.);
}

fn wall(w: &mut World, site: Site, face: Real, height: f32) -> Entity {
    spawn(
        w,
        (
            site,
            RigidBody::Static,
            Position(xy(face + 0.0625, 0.)),
            slab(height),
            CollisionLayers::from_bits(2, 1),
            Friction::ZERO,
            Restitution::ZERO,
        ),
    )
}

fn mover(w: &mut World, site: Site, x: Real) -> Entity {
    spawn(
        w,
        (
            site,
            RigidBody::Dynamic,
            Position(xy(x, 0.75)),
            LinearVelocity(Vector::X * 2.),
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

#[derive(Debug, PartialEq)]
struct Sample {
    pos: RVector,
    vel: Vector,
    edges: Vec<(usize, bool)>,
    contact_total: Vector,
    absolute_total: f32,
}

#[derive(Debug, PartialEq)]
struct Impact {
    state: Sample,
    applied: Momentum,
}

fn sample(w: &World, body: Entity, walls: &[Entity; 2]) -> Sample {
    assert_eq!(w.get::<ComputedMass>(body).unwrap().value(), 1.);
    assert!(w.get::<Sleeping>(body).is_none());
    let mut out = Sample {
        pos: w.get::<Position>(body).unwrap().0,
        vel: w.get::<LinearVelocity>(body).unwrap().0,
        edges: vec![],
        contact_total: Vector::ZERO,
        absolute_total: 0.,
    };
    for p in w.resource::<ContactGraph>().contact_pairs_with(body) {
        let first = p.collider1 == body;
        let other = if first { p.collider2 } else { p.collider1 };
        assert_eq!((p.body1, p.body2), (Some(p.collider1), Some(p.collider2)));
        out.edges.push((
            walls.iter().position(|w| *w == other).unwrap(),
            p.is_touching(),
        ));
        let sign = if first { -1. } else { 1. };
        out.contact_total += sign * p.total_normal_impulse();
        out.absolute_total += p
            .manifolds
            .iter()
            .flat_map(|m| &m.points)
            .map(|p| p.normal_impulse.abs())
            .sum::<f32>();
    }
    out
}

fn impacts(routed: bool, order: &[usize]) -> [Vec<Impact>; 2] {
    let (mut app, sites) = step_app(routed);
    let mut walls = [Entity::PLACEHOLDER; 2];
    let mut balls = walls;
    for &i in order {
        walls[i] = wall(app.world_mut(), sites[i], i as Real / 8., 0.125);
        balls[i] = mover(app.world_mut(), sites[i], -0.5);
        if routed {
            assert_eq!(
                key(app.world(), balls[i]),
                Key::new(ProxyId::new(0), Kind::Dynamic)
            );
        }
    }
    observe_momentum(&mut app, balls);
    let mut traces = [vec![], vec![]];
    for step in 1..=20 {
        if step == 6 || step == 8 {
            for &i in order {
                *app.world_mut().get_mut::<Collider>(walls[i]).unwrap() = slab(1.);
            }
        }
        let before = balls.map(|e| app.world().get::<LinearVelocity>(e).map(|v| v.0.x));
        app.world_mut()
            .resource_mut::<Velocities>()
            .samples
            .iter_mut()
            .for_each(Vec::clear);
        app.update();
        for &i in order {
            let state = sample(app.world(), balls[i], &walls);
            let applied = momentum(app.world(), i, before[i].unwrap(), state.vel.x);
            if state.absolute_total > 1. || step == 20 {
                eprintln!("routed {routed} {order:?} role {i} step {step} {state:?} {applied:?}");
            }
            traces[i].push(Impact { state, applied });
        }
    }
    traces
}

#[test]
fn site_routing_impact() {
    let [a, _] = impacts(false, &[0]);
    let [_, b] = impacts(false, &[1]);
    let [_, wrong] = impacts(false, &[0, 1]);
    let arrest = |trace: &[Impact]| trace.iter().position(|hit| hit.state.vel.x == 0.).unwrap() + 1;
    assert_eq!((arrest(&a), arrest(&b), arrest(&wrong)), (13, 17, 13));
    assert_eq!(wrong[12], a[12]);
    assert!(wrong[12].state.edges.contains(&(0, true)));
    let controls = [a, b];
    for (i, trace) in controls.iter().enumerate() {
        // Contact statistics sum accumulated impulses, not the changes
        // actually applied. The latter include warm starts and cancellations.
        let arrest = 12 + 4 * i;
        for (step, Impact { state, applied }) in trace.iter().enumerate() {
            assert_eq!(applied.net, if step == arrest { -2. } else { 0. });
            assert_eq!(state.contact_total, Vector::NEG_X * state.absolute_total);
            assert!(state.edges.len() <= 1 && state.edges.iter().all(|e| e.0 == i));
            if step < arrest {
                assert_eq!(applied.magnitude, 0.);
                assert_eq!(state.absolute_total, 0.);
            } else if step == arrest {
                assert!(applied.magnitude > applied.net.abs());
                assert_ne!(applied.magnitude, f64::from(state.absolute_total));
            }
            assert_eq!(state.absolute_total > 1., step == arrest);
        }
        assert_eq!(trace[19].state.vel - Vector::X * 2., Vector::NEG_X * 2.);
    }
    for order in [[0, 1], [1, 0]] {
        assert_eq!(impacts(true, &order), controls);
    }
}

fn visits(world: &World) -> [usize; 2] {
    world
        .resource::<Sites>()
        .spaces
        .each_ref()
        .map(|s| s.visits.swap(0, Ordering::Relaxed))
}

fn caster(w: &mut World, site: Site) -> Entity {
    spawn(
        w,
        (
            site,
            RayCaster::new(RVector::ZERO, Dir::X).with_max_hits(1),
            ShapeCaster::new(ball(), RVector::ZERO, Rot::IDENTITY, Dir::X).with_max_hits(1),
        ),
    )
}

fn check_caster(w: &World, e: Entity, target: Option<Entity>) {
    assert_eq!(
        w.get::<RayHits>(e)
            .unwrap()
            .iter()
            .map(|h| h.entity)
            .collect::<Vec<_>>(),
        target.as_slice()
    );
    assert_eq!(
        w.get::<ShapeHits>(e)
            .unwrap()
            .iter()
            .map(|h| h.entity)
            .collect::<Vec<_>>(),
        target.as_slice()
    );
}

fn queries(
    (mut app, sites): (App, [Site; 2]),
    routed: bool,
    index: usize,
    local: bool,
) -> (Option<f32>, Option<f32>, RVector, Vector, Vector) {
    let site = sites[index];
    let target = local.then(|| wall(app.world_mut(), site, 2., 1.));
    if routed {
        wall(app.world_mut(), sites[1 - index], 1., 1.);
    }
    let e = caster(app.world_mut(), site);
    app.update();
    check_caster(app.world(), e, target);
    if routed {
        let counts = visits(app.world());
        assert_eq!((counts[index], counts[1 - index]), (8, 0));
    }
    let result = app
        .world_mut()
        .run_system_once(move |mut controller: MoveAndSlide| {
            let run = |m: &MoveAndSlide| {
                let q = &m.spatial_query;
                let filter = &SpatialQueryFilter::default();
                let config = &ShapeCastConfig::from_max_distance(4.);
                let shape = ball();
                let origin = RVector::ZERO;
                let rot = Rot::IDENTITY;
                let ray = q.cast_ray(origin, Dir::X, 4., true, filter);
                let cast = q.cast_shape(&shape, origin, rot, Dir::X, config, filter);
                assert_eq!(ray.as_ref().map(|h| h.entity), target);
                assert_eq!(cast.as_ref().map(|h| h.entity), target);
                let only_local = |e| {
                    assert_eq!(Some(e), target);
                    true
                };
                assert_eq!(
                    q.cast_ray_predicate(origin, Dir::X, 4., true, filter, &only_local)
                        .map(|h| h.entity),
                    target
                );
                assert_eq!(
                    q.cast_shape_predicate(
                        &shape,
                        origin,
                        rot,
                        Dir::X,
                        config,
                        filter,
                        &only_local
                    )
                    .map(|h| h.entity),
                    target
                );
                assert_eq!(
                    q.ray_hits(origin, Dir::X, 4., 2, true, filter)
                        .iter()
                        .map(|h| h.entity)
                        .collect::<Vec<_>>(),
                    target.as_slice()
                );
                assert_eq!(
                    q.shape_hits(&shape, origin, rot, Dir::X, 2, config, filter)
                        .iter()
                        .map(|h| h.entity)
                        .collect::<Vec<_>>(),
                    target.as_slice()
                );
                let mut callbacks = vec![];
                q.ray_hits_callback(origin, Dir::X, 4., true, filter, |h| {
                    callbacks.push(h.entity);
                    false
                });
                assert_eq!(callbacks, target.as_slice());
                callbacks.clear();
                q.shape_hits_callback(&shape, origin, rot, Dir::X, config, filter, |h| {
                    callbacks.push(h.entity);
                    false
                });
                assert_eq!(callbacks, target.as_slice());
                assert_eq!(
                    q.project_point(origin, true, filter).map(|h| h.entity),
                    target
                );
                assert_eq!(
                    q.project_point_predicate(origin, true, filter, &only_local)
                        .map(|h| h.entity),
                    target
                );
                let point = xy(2.0625, 0.);
                assert_eq!(q.point_intersections(point, filter), target.as_slice());
                assert_eq!(
                    q.shape_intersections(&shape, point, rot, filter),
                    target.as_slice()
                );
                assert_eq!(
                    q.aabb_intersections_with_aabb(ColliderAabb::new(origin, Vector::splat(4.))),
                    target.as_slice()
                );
                let excluded = &SpatialQueryFilter::default().with_excluded_entities(target);
                assert!(q.cast_ray(origin, Dir::X, 4., true, excluded).is_none());
                assert!(
                    q.cast_shape(&shape, origin, rot, Dir::X, config, excluded)
                        .is_none()
                );
                let offset = m.depenetrate(&shape, xy(1.95, 0.), rot, &default(), filter);
                assert_eq!(offset.x < 0., local);
                let mut hits = vec![];
                let output = m.move_and_slide(
                    &shape,
                    origin,
                    rot,
                    Vector::X * 3. + Vector::Y * 0.25,
                    Duration::from_secs(1),
                    &default(),
                    filter,
                    |h| {
                        hits.push(h.entity);
                        MoveAndSlideHitResponse::Accept
                    },
                );
                assert_eq!(hits, target.as_slice());
                assert_eq!(output.position.x < 2., local);
                (
                    ray.map(|h| h.distance),
                    cast.map(|h| h.distance),
                    output.position,
                    output.projected_velocity,
                    offset,
                )
            };
            if routed {
                controller.at_site(site, run).unwrap()
            } else {
                run(&controller)
            }
        })
        .unwrap();
    if routed {
        let counts = visits(app.world());
        eprintln!("local={local}, spatial entries {counts:?}, result {result:?}");
        assert!(counts[index] >= 4 * 17);
        assert_eq!(counts[1 - index], 0);
        app.world_mut().entity_mut(e).remove::<Site>();
        app.update();
        check_caster(app.world(), e, None);
        assert_eq!(visits(app.world()), [0, 0]);
        app.world_mut().entity_mut(e).insert(site);
        app.update();
        check_caster(app.world(), e, target);
        visits(app.world());
        app.world_mut().entity_mut(e).insert(Site {
            generation: 0,
            ..site
        });
        app.update();
        check_caster(app.world(), e, None);
        assert_eq!(visits(app.world()), [0, 0]);
    }
    result
}

#[test]
fn site_routing_queries_and_slide() {
    for local in [true, false] {
        let control = queries(step_app(false), false, 0, local);
        for index in [0, 1] {
            assert_eq!(queries(step_app(true), true, index, local), control);
        }
    }
}

#[test]
fn site_routing_schedule() {
    use bevy::ecs::system::{IntoSystem, System};
    for routed in [false, true] {
        let (mut app, _) = step_app(routed);
        app.update();
        let schedule = app.get_schedule(PhysicsSchedule).unwrap();
        let systems = schedule.systems().unwrap().collect::<Vec<_>>();
        let index = |ty| {
            let mut indices = systems
                .iter()
                .enumerate()
                .filter(|(_, (_, s))| s.system_type() == ty);
            let i = indices.next().unwrap().0;
            assert!(indices.next().is_none());
            i
        };
        let pre = index(if routed {
            IntoSystem::into_system(update_site_aabbs::<Collider>).system_type()
        } else {
            IntoSystem::into_system(update_moved_collider_aabbs::<Collider>).system_type()
        });
        let clear = index(if routed {
            IntoSystem::into_system(clear_site_moves).system_type()
        } else {
            IntoSystem::into_system(clear_moved_proxies).system_type()
        });
        let post = index(if routed {
            IntoSystem::into_system(update_site_solver_aabbs::<Collider>).system_type()
        } else {
            IntoSystem::into_system(update_solver_body_aabbs::<Collider>).system_type()
        });
        let graph = schedule.graph();
        let collection = graph
            .systems_in_set(BroadPhaseSystems::CollectCollisions.intern())
            .unwrap();
        assert_eq!(collection.len(), 1);
        let collect = systems
            .iter()
            .position(|(id, _)| collection.contains(id))
            .unwrap();
        let narrow = graph
            .systems_in_set(NarrowPhaseSystems::Update.intern())
            .unwrap();
        assert_eq!(narrow.len(), 1);
        let contacts = systems
            .iter()
            .position(|(id, _)| narrow.contains(id))
            .unwrap();
        assert!(pre < collect && collect < contacts && contacts < clear && clear < post);
        for set in [
            ColliderTreeSystems::BeginOptimize.intern(),
            ColliderTreeSystems::EndOptimize.intern(),
            SolverSystems::ContinuousCollision.intern(),
        ] {
            assert!(
                graph
                    .systems_in_set(set)
                    .map_or(true, |systems| systems.is_empty())
            );
        }
        eprintln!(
            "schedule pre {pre}, collect {collect}, narrow {contacts}, clear {clear}, post {post}"
        );
    }
}

fn pending(space: &Space) -> Vec<Key> {
    let mut keys = space.moves.proxies().to_vec();
    let mut native = vec![];
    for kind in Kind::ALL {
        let tree = space.trees.tree_for_type(kind);
        for &id in tree.moved_proxies.iter() {
            let k = Key::new(id, kind);
            assert!(space.moves.contains(k));
            assert!(tree.get_proxy(id).is_some());
            native.push(k);
        }
    }
    let order = |k: &Key| (k.tree_type() as u8, k.id().index());
    keys.sort_by_key(order);
    native.sort_by_key(order);
    assert_eq!(keys, native);
    keys
}

#[derive(Resource, Default)]
struct Before {
    keys: [Vec<Key>; 2],
    workers: usize,
}

fn workers(bits: &mut EnlargedProxiesBitVec) -> usize {
    bits.thread_local
        .iter_mut()
        .filter(|v| v.borrow().count_ones() > 0)
        .count()
}

fn observe(app: &mut App) {
    app.init_resource::<Before>().add_systems(
        PhysicsSchedule,
        (|mut before: ResMut<Before>, mut sites: ResMut<Sites>| {
            before.keys = sites.spaces.each_ref().map(pending);
            before.workers = workers(&mut sites.spaces[1].scratch.kinematic_proxies);
        })
        .after(ColliderTreeSystems::UpdateAabbs)
        .before(BroadPhaseSystems::CollectCollisions),
    );
}

fn bounds(w: &World, index: usize, entity: Entity) -> (ColliderAabb, ColliderAabb) {
    let key = key(w, entity);
    let tree = w.resource::<Sites>().spaces[index]
        .trees
        .tree_for_type(key.tree_type());
    let tight = *w.get::<ColliderAabb>(entity).unwrap();
    let fat = w.get::<EnlargedAabb>(entity).unwrap().get();
    assert!(fat.contains(&tight));
    assert_eq!(tree.get_proxy_aabb(key.id()), Some(Aabb::from(fat)));
    let mut found = false;
    tree.aabb_traverse(Aabb::from(tight), |id| {
        found |= tree.get_proxy(id).unwrap().collider == entity;
        true
    });
    assert!(found);
    (tight, fat)
}

#[test]
fn site_routing_both_passes() {
    for order in [[0, 1], [1, 0]] {
        let (mut app, sites) = step_app(true);
        observe(&mut app);
        let w = app.world_mut();
        let mut colliders = [[Entity::PLACEHOLDER; 4]; 2];
        let mut owners = [Entity::PLACEHOLDER; 2];
        for i in order {
            let site = sites[i];
            let body = spawn(w, (site, RigidBody::Dynamic, SleepingDisabled));
            owners[i] = body;
            colliders[i] = [
                spawn(
                    w,
                    (OwnedBy(body), ChildOf(body), ball(), CollisionLayers::NONE),
                ),
                spawn(
                    w,
                    (site, RigidBody::Kinematic, ball(), CollisionLayers::NONE),
                ),
                spawn(w, (site, RigidBody::Static, ball(), CollisionLayers::NONE)),
                spawn(w, (site, ball(), CollisionLayers::NONE)),
            ];
        }
        app.update();
        let zeros = Kind::ALL.map(|kind| Key::new(ProxyId::new(0), kind));
        for i in 0..2 {
            assert_eq!(colliders[i].map(|e| key(app.world(), e)), zeros);
            assert_eq!(
                app.world().get::<ColliderOf>(colliders[i][0]).unwrap().body,
                owners[i]
            );
        }
        let initial = bounds(app.world(), 0, colliders[0][1]);
        app.world_mut()
            .get_mut::<Position>(colliders[0][1])
            .unwrap()
            .0
            .x += 1. / 1024.;
        app.update();
        let inside = bounds(app.world(), 0, colliders[0][1]);
        assert_ne!(initial.0, inside.0);
        assert_eq!(initial.1, inside.1);
        assert_eq!(app.world().resource::<Before>().keys, [vec![], vec![]]);
        for n in 1..=2 {
            for i in 0..n {
                let mut moved = colliders[i];
                moved[0] = owners[i];
                for e in moved {
                    app.world_mut().get_mut::<Position>(e).unwrap().0.x += 2.;
                }
            }
            app.update();
            for i in 0..2 {
                let world = app.world();
                assert_eq!(
                    world.resource::<Before>().keys[i],
                    if i < n { zeros.to_vec() } else { vec![] }
                );
                assert!(pending(&world.resource::<Sites>().spaces[i]).is_empty());
                for e in colliders[i] {
                    let (tight, _) = bounds(world, i, e);
                    assert!((tight.center().x - 2. * (n - i) as Real).abs() < 0.002);
                }
            }
        }
        for body in owners {
            app.world_mut()
                .entity_mut(body)
                .insert((LinearVelocity(Vector::X * 8.), SpeculativeCcd::new(0.0625)));
        }
        app.update();
        assert_eq!(app.world().resource::<Before>().keys, [vec![], vec![]]);
        for i in 0..2 {
            let w = app.world();
            let e = colliders[i][0];
            let (tight, _) = bounds(w, i, e);
            assert!(tight.max.x > w.get::<Position>(e).unwrap().0.x as f32 + 0.18);
            assert_eq!(pending(&w.resource::<Sites>().spaces[i]), [zeros[0]]);
            app.world_mut()
                .entity_mut(owners[i])
                .insert(LinearVelocity::ZERO);
        }
        app.update();
        assert_eq!(
            app.world().resource::<Before>().keys,
            [vec![zeros[0]], vec![zeros[0]]]
        );
        assert!(
            app.world()
                .resource::<Sites>()
                .spaces
                .iter()
                .all(|s| pending(s).is_empty())
        );
    }
}

// Charge every callback before doing any application filtering.
fn budget(m: &MoveAndSlide, at: RVector) -> Result<usize, usize> {
    let mut count = 0;
    m.spatial_query.aabb_intersections_with_aabb_callback(
        ColliderAabb::new(at, Vector::splat(5000.)),
        |_| {
            count += 1;
            count <= 4096
        },
    );
    if count > 4096 { Err(count) } else { Ok(count) }
}

fn check_kinematic(w: &World, e: Entity, y: Real) {
    let position = w.get::<Position>(e).unwrap().0;
    assert_eq!(position.y, y);
    // Native AABB coordinates round outward to f32 even in f64 builds.
    let tolerance =
        w.resource::<NarrowPhaseConfig>().contact_tolerance * w.resource::<PhysicsLengthUnit>().0;
    assert_eq!(
        bounds(w, 1, e).0,
        ball().aabb(position, Rot::IDENTITY, tolerance)
    );
}

#[test]
fn site_routing_parallel_refits_and_budget() {
    let (mut app, [a, b]) = step_app(true);
    observe(&mut app);
    let w = app.world_mut();
    let single = spawn(w, (a, RigidBody::Kinematic, Position(xy(2., 0.)), ball()));
    // Distribute insertions across the range while keeping slots consecutive.
    let batch: Vec<_> = (0..4096)
        .map(|i| {
            let x = ((i * 1543) % 4096) as Real;
            spawn(w, (b, RigidBody::Kinematic, Position(xy(x, 0.)), ball()))
        })
        .collect();
    assert_eq!(key(w, single), key(w, batch[0]));
    app.update();
    let w = app.world_mut();
    let spaces = &w.resource::<Sites>().spaces;
    assert!(
        spaces[0].trees.kinematic_tree.proxies.capacity()
            < spaces[1].trees.kinematic_tree.proxies.capacity()
    );
    for i in [63, 64] {
        assert_eq!(key(w, batch[i]).id().index(), i);
        w.get_mut::<Position>(batch[i]).unwrap().0.y = 1.;
    }
    app.update();
    let w = app.world_mut();
    let sparse = [63, 64].map(|i| key(w, batch[i]));
    assert_eq!(w.resource::<Before>().keys, [vec![], sparse.to_vec()]);
    for i in [63, 64] {
        check_kinematic(w, batch[i], 1.);
    }
    for &e in batch.iter().chain([&single]) {
        w.get_mut::<Position>(e).unwrap().0.y = 2.;
        w.get_mut::<LinearVelocity>(e).unwrap().0.y = 8.;
    }
    app.update();
    let w = app.world_mut();
    let before = w.resource::<Before>();
    let pool = bevy::tasks::ComputeTaskPool::get().thread_num();
    let expected = [
        vec![key(w, single)],
        batch.iter().map(|&e| key(w, e)).collect(),
    ];
    assert_eq!(before.keys, expected);
    let pre = before.workers;
    let post = workers(
        &mut w.resource_mut::<Sites>().spaces[1]
            .scratch
            .kinematic_proxies,
    );
    eprintln!("4097 kinematics, pool {pool}, nonempty thread-local vectors pre {pre}, post {post}");
    assert!(pre > 0 && post > 0);
    assert_eq!(
        w.resource::<Sites>().spaces.each_ref().map(pending),
        expected
    );
    // Use the solver's actual substep displacement in this precision.
    let (mut control, _) = step_app(false);
    let isolated = spawn(
        control.world_mut(),
        (
            RigidBody::Kinematic,
            Position(xy(2., 2.)),
            LinearVelocity(Vector::Y * 8.),
            ball(),
        ),
    );
    control.update();
    let endpoint = control.world().get::<Position>(isolated).unwrap().0;
    assert!(endpoint.y > 2.);
    assert_eq!(w.get::<Position>(single).unwrap().0, endpoint);
    assert_eq!(
        bounds(w, 0, single).0,
        *control.world().get::<ColliderAabb>(isolated).unwrap()
    );
    for i in [0, 63, 64, 4095] {
        check_kinematic(w, batch[i], endpoint.y);
    }
    for &e in batch.iter().chain([&single]) {
        w.get_mut::<LinearVelocity>(e).unwrap().0 = Vector::ZERO;
    }
    app.update();
    let w = app.world_mut();
    assert_eq!(w.resource::<Before>().keys, expected);
    assert!(
        w.resource::<Sites>()
            .spaces
            .iter()
            .all(|s| pending(s).is_empty())
    );
    for over in [false, true] {
        let w = app.world_mut();
        if over {
            // One extra beyond the refusal proves the callback stopped.
            for x in [-1., 4096.] {
                spawn(
                    w,
                    (b, RigidBody::Kinematic, Position(xy(x, endpoint.y)), ball()),
                );
            }
        }
        if over {
            app.update();
        }
        let w = app.world_mut();
        for site in [a, b] {
            visits(w);
            let counts = w
                .run_system_once(move |mut m: MoveAndSlide| {
                    m.at_site(site, |m| {
                        let start = xy(-2., endpoint.y);
                        let first = budget(m, start);
                        let end = m
                            .move_and_slide(
                                &ball(),
                                start,
                                Rot::IDENTITY,
                                Vector::X * 5.,
                                Duration::from_secs(1),
                                &default(),
                                &default(),
                                |_| MoveAndSlideHitResponse::Accept,
                            )
                            .position;
                        assert!(end.x > start.x && end.x < 2.);
                        [first, budget(m, end)]
                    })
                })
                .unwrap()
                .unwrap();
            assert_eq!(
                counts,
                [if site == a {
                    Ok(1)
                } else if over {
                    Err(4097)
                } else {
                    Ok(4096)
                }; 2]
            );
            let entries = visits(w);
            assert_eq!(entries[usize::from(site == a)], 0);
            assert!(entries[usize::from(site == b)] > 0);
        }
    }
}

fn available(w: &mut World, site: Site) -> bool {
    w.run_system_once(move |mut m: MoveAndSlide| {
        m.at_site(site, |m| {
            m.spatial_query
                .aabb_intersections_with_aabb(ColliderAabb::new(RVector::ZERO, Vector::splat(10.)))
        })
    })
    .unwrap()
    .is_ok()
}

#[test]
fn site_routing_withdraw_and_reuse() {
    let (mut app, [a, b]) = step_app(true);
    observe(&mut app);
    let [left, right] = [a, b].map(|site| wall(app.world_mut(), site, 0., 1.));
    app.update();
    let w = app.world_mut();
    assert!(
        w.resource::<Sites>()
            .spaces
            .iter()
            .all(|s| pending(s).is_empty())
    );
    let [gone, keep] = [a, b].map(|site| mover(w, site, -0.125 - 1. / 128.));
    let zero = Key::new(ProxyId::new(0), Kind::Dynamic);
    let old = w.resource::<Sites>().live[&gone];
    assert_eq!([key(w, gone), key(w, keep)], [zero; 2]);
    w.entity_mut(gone).despawn();
    w.flush();
    assert_eq!(
        w.resource::<Sites>().spaces.each_ref().map(pending),
        [vec![], vec![zero]]
    );
    app.update();
    let w = app.world_mut();
    assert_eq!(w.resource::<Before>().keys, [vec![], vec![zero]]);
    let state = sample(w, keep, &[left, right]);
    eprintln!("gap response {state:?}");
    assert_eq!(state.edges.len(), 1);
    assert_eq!(state.edges[0].0, 1);
    assert_eq!(state.contact_total, Vector::NEG_X * 2.);
    assert_eq!(state.vel, Vector::ZERO);
    w.entity_mut(left).despawn();
    w.flush();
    let fresh = w.resource_mut::<Sites>().occupy(0, a.root);
    let new_wall = wall(w, fresh, 0., 1.);
    let new_ball = mover(w, fresh, -0.125);
    assert_eq!(key(w, new_ball), zero);
    assert!(!available(w, a));
    assert!(w.resource_mut::<Sites>().writer(gone, Some(old)).is_none());
    assert!(!available(w, fresh) && available(w, b));
    app.update();
    assert!(available(app.world_mut(), fresh));
    let w = app.world();
    assert!(w.resource::<ContactGraph>().contains(new_ball, new_wall));
    assert!(w.resource::<ContactGraph>().contains(keep, right));
    assert!(!w.resource::<ContactGraph>().contains(new_ball, right));
    assert_eq!(w.get::<LinearVelocity>(new_ball).unwrap().0, Vector::ZERO);
    bounds(w, 0, new_ball);
    bounds(w, 1, keep);
}

#[test]
fn site_routing_pair_policy() {
    for sensor in [false, true] {
        let (mut app, [a, b]) = step_app(true);
        let w = app.world_mut();
        let [left, right] = [a, b].map(|site| wall(w, site, 0., 1.));
        if sensor {
            w.entity_mut(left)
                .insert((Sensor, CollisionEventsEnabled, slab(1.)));
        } else {
            w.entity_mut(left)
                .insert((Reject, ActiveCollisionHooks::FILTER_PAIRS));
        }
        let [ghost, solid] = [a, b].map(|site| mover(w, site, -0.125));
        app.update();
        let w = app.world();
        let graph = w.resource::<ContactGraph>();
        let refused = &w.resource::<Refused>().0;
        if sensor {
            let (edge, pair) = graph.get(ghost, left).unwrap();
            assert!(edge.events_enabled() && !pair.generates_constraints());
            assert_eq!(pair.total_normal_impulse_magnitude(), 0.);
            assert!(refused.is_empty());
        } else {
            assert!(!graph.contains(ghost, left));
            assert_eq!(refused, &[(ghost, left)]);
        }
        assert_eq!(w.get::<LinearVelocity>(ghost).unwrap().0.x, 2.);
        assert_eq!(w.get::<LinearVelocity>(solid).unwrap().0.x, 0.);
        assert!(graph.get(solid, right).unwrap().1.generates_constraints());
        assert_eq!(graph.active_pairs().len(), 1 + usize::from(sensor));
    }
}

#[test]
fn site_routing_moving_pair_orientations() {
    let (mut app, sites) = step_app(true);
    let mut bodies = [[Entity::PLACEHOLDER; 2]; 2];
    for i in 0..2 {
        for j in [i, 1 - i] {
            let sign = if j == 0 { 1. } else { -1. };
            let e = mover(app.world_mut(), sites[i], -0.125 * sign);
            app.world_mut().entity_mut(e).insert((
                LinearVelocity(Vector::X * (sign as f32 * 2.)),
                CollisionLayers::from_bits(1 << j, 2 >> j),
            ));
            bodies[i][j] = e;
        }
    }
    app.update();
    let w = app.world();
    let graph = w.resource::<ContactGraph>();
    assert_eq!(graph.active_pairs().len(), 2);
    for (i, pair) in bodies.into_iter().enumerate() {
        let (edge, contacts) = graph.get(pair[0], pair[1]).unwrap();
        assert_eq!(edge.collider1, pair[i]);
        assert!(contacts.total_normal_impulse_magnitude() > 0.);
        for body in pair {
            assert_eq!(w.get::<LinearVelocity>(body).unwrap().0, Vector::ZERO);
        }
    }
}

#[test]
fn site_routing_refusal_and_recovery() {
    let (mut app, [a, b]) = step_app(true);
    let w = app.world_mut();
    let wall_a = wall(w, a, 1., 1.);
    let wall_b = wall(w, b, 1., 1.);
    let ray = caster(w, a);
    let peer = caster(w, b);
    app.update();
    check_caster(app.world(), ray, Some(wall_a));
    let saved = bounds(app.world(), 0, wall_a);
    let original = key(app.world(), wall_a);
    let w = app.world_mut();
    w.entity_mut(wall_a).insert(b);
    w.get_mut::<Position>(wall_a).unwrap().0.x += 3.;
    w.get_mut::<Position>(wall_b).unwrap().0.x += 1.;
    let stationary = mover(w, a, 1. - 0.125);
    w.entity_mut(stationary).insert(LinearVelocity::ZERO);
    visits(w);
    for edit in 0..4 {
        let w = app.world_mut();
        match edit {
            0 => (),
            1 => {
                w.entity_mut(wall_a).remove::<Site>();
            }
            2 => {
                w.entity_mut(wall_a).insert((a, OwnedBy(wall_b)));
            }
            _ => {
                w.entity_mut(wall_a)
                    .remove::<OwnedBy>()
                    .insert(Key::PLACEHOLDER);
            }
        }
        assert!(!available(w, a));
        app.update();
        let w = app.world_mut();
        assert_eq!(visits(w), [0, 8]);
        check_caster(w, peer, Some(wall_b));
        assert_eq!(w.get::<RayHits>(peer).unwrap()[0].distance, 2.);
        check_caster(w, ray, None);
        assert_eq!(*w.get::<ColliderAabb>(wall_a).unwrap(), saved.0);
        assert_eq!(w.get::<EnlargedAabb>(wall_a).unwrap().get(), saved.1);
        assert_eq!(
            w.resource::<Sites>().spaces[0]
                .trees
                .static_tree
                .get_proxy_aabb(original.id()),
            Some(Aabb::from(saved.1))
        );
        assert_eq!(
            pending(&w.resource::<Sites>().spaces[0]),
            [key(w, stationary)]
        );
        assert!(w.resource::<ContactGraph>().active_pairs().is_empty());
        assert!(bounds(w, 1, wall_b).0.center().x > 2.);
    }
    app.world_mut().entity_mut(wall_a).insert(original);
    app.update();
    let w = app.world_mut();
    assert!(bounds(w, 0, wall_a).0.center().x > 4.);
    assert!(pending(&w.resource::<Sites>().spaces[0]).is_empty());
    assert!(available(w, a));
    w.entity_mut(wall_a).insert((b, ColliderDisabled));
    w.flush();
    assert_eq!(key(w, wall_a), Key::PLACEHOLDER);
    assert!(!w.resource::<Sites>().live.contains_key(&wall_a));
    w.entity_mut(a.root).despawn();
    w.flush();
    assert!(!available(w, a));
    assert!(available(w, b));
    app.update();
    check_caster(app.world(), ray, None);
}

#[test]
fn site_routing_local_limits_and_exclusions() {
    assert_eq!(local_limits(true), local_limits(false));
}

fn local_limits(routed: bool) -> Vec<Vec<bool>> {
    let (mut app, [a, b]) = step_app(routed);
    let w = app.world_mut();
    if routed {
        wall(w, b, 0.5, 1.);
    }
    let near = wall(w, a, 1., 1.);
    let far = wall(w, a, 2., 1.);
    let e = caster(w, a);
    let filter = SpatialQueryFilter::default().with_excluded_entities([near]);
    w.get_mut::<RayCaster>(e).unwrap().query_filter = filter.clone();
    w.get_mut::<ShapeCaster>(e).unwrap().query_filter = filter.clone();
    app.update();
    check_caster(app.world(), e, Some(far));
    let w = app.world_mut();
    let tight = w.get::<ColliderAabb>(near).unwrap();
    let fat = w.get::<EnlargedAabb>(near).unwrap().get();
    let probe = ColliderAabb::new(
        xy(((tight.min.x + fat.min.x) * 0.5) as Real, 0.),
        Vector::splat(0.001),
    );
    assert!(probe.intersects(&fat) && !probe.intersects(tight));
    let calls = w
        .run_system_once(move |mut m: MoveAndSlide| {
            let run = |m: &MoveAndSlide| {
                let mut calls = vec![];
                let q = &m.spatial_query;
                let origin = RVector::ZERO;
                let rot = Rot::IDENTITY;
                let cfg = &ShapeCastConfig::from_max_distance(3.);
                let all = &SpatialQueryFilter::default();
                assert!(q.aabb_intersections_with_aabb(probe).is_empty());
                assert_eq!(
                    q.cast_ray_predicate(origin, Dir::X, 3., true, all, &|e| e != near)
                        .unwrap()
                        .entity,
                    far
                );
                assert_eq!(
                    q.cast_shape_predicate(&ball(), origin, rot, Dir::X, cfg, all, &|e| e != near)
                        .unwrap()
                        .entity,
                    far
                );
                assert_eq!(
                    q.project_point_predicate(origin, true, all, &|e| e != near)
                        .unwrap()
                        .entity,
                    far
                );
                assert_eq!(q.ray_hits(origin, Dir::X, 3., 1, true, all).len(), 1);
                assert_eq!(
                    q.shape_hits(&ball(), origin, rot, Dir::X, 1, cfg, all)
                        .len(),
                    1
                );
                for stop in [true, false] {
                    let mut rays = vec![];
                    let mut shapes = vec![];
                    q.ray_hits_callback(origin, Dir::X, 3., true, all, |h| {
                        rays.push(h.entity);
                        !stop
                    });
                    q.shape_hits_callback(&ball(), origin, rot, Dir::X, cfg, all, |h| {
                        shapes.push(h.entity);
                        !stop
                    });
                    // Native ray_traverse_all and sweep_traverse_all currently
                    // discard the callback bool. Compare callback order and counts
                    // to ordinary storage. AABB traversal does stop on false.
                    let mut overlaps = vec![];
                    q.aabb_intersections_with_aabb_callback(
                        ColliderAabb::new(origin, Vector::splat(4.)),
                        |e| {
                            overlaps.push(e);
                            !stop
                        },
                    );
                    assert_eq!(overlaps.len(), if stop { 1 } else { 2 });
                    for hits in [rays, shapes, overlaps] {
                        assert!(hits.iter().all(|&e| e == near || e == far));
                        if !stop {
                            assert_eq!(hits.len(), 2);
                            assert!(hits.contains(&near) && hits.contains(&far));
                        }
                        calls.push(hits.iter().map(|&e| e == near).collect());
                    }
                }
                calls
            };
            if routed {
                m.at_site(a, run).unwrap()
            } else {
                run(&m)
            }
        })
        .unwrap();
    if routed {
        assert_eq!(visits(w), [56, 0]);
        eprintln!(
            "callback counts {:?}",
            calls.iter().map(Vec::len).collect::<Vec<_>>()
        );
    }
    calls
}

#[test]
fn site_routing_attached_owner_and_exclusions() {
    let (mut app, [a, b]) = step_app(true);
    let w = app.world_mut();
    let owner = spawn(w, (a, RigidBody::Dynamic));
    let child = || (OwnedBy(owner), ChildOf(owner), ball());
    let one = spawn(w, child());
    let two = spawn(w, child());
    let other = spawn(w, (b, RigidBody::Dynamic, ball()));
    #[cfg(feature = "xpbd_joints")]
    {
        let linked = spawn(w, (a, RigidBody::Dynamic, ball()));
        w.spawn((FixedJoint::new(owner, linked), JointCollisionDisabled));
    }
    app.update();
    let w = app.world_mut();
    assert!(w.resource::<ContactGraph>().active_pairs().is_empty());
    let saved = bounds(w, 0, one);
    let sibling = bounds(w, 0, two);
    w.entity_mut(one).insert(OwnedBy(other));
    w.get_mut::<Position>(owner).unwrap().0.x += 1.;
    assert!(!available(w, a));
    assert!(available(w, b));
    app.update();
    let w = app.world_mut();
    assert_eq!(bounds(w, 0, one), saved);
    assert_eq!(bounds(w, 0, two), sibling);
    w.entity_mut(one).insert(OwnedBy(owner));
    app.update();
    assert!(available(app.world_mut(), a));
    assert_ne!(bounds(app.world(), 0, one), saved);
}

#[test]
fn site_routing_dependent_casters() {
    for child in [false, true] {
        let (mut app, [a, b]) = step_app(true);
        let w = app.world_mut();
        let left = wall(w, a, 2., 1.);
        let right = wall(w, b, 1., 1.);
        let owner = spawn(w, (a, RigidBody::Static, Position(xy(1., 4.))));
        let proxy = if child {
            spawn(w, (OwnedBy(owner), ChildOf(owner), ball()))
        } else {
            w.entity_mut(owner).insert(ball());
            owner
        };
        let dependent = caster(w, a);
        w.entity_mut(dependent)
            .remove::<Site>()
            .insert(OwnedBy(owner));
        let peer = caster(w, b);
        app.update();
        let w = app.world_mut();
        let live = &w.resource::<Sites>().live;
        assert_eq!(live[&proxy].owner, owner);
        assert_eq!(live.contains_key(&owner), !child);
        assert!(!live.contains_key(&dependent));
        check_caster(w, dependent, Some(left));
        check_caster(w, peer, Some(right));
        assert_eq!(visits(w), [8, 8]);
        w.entity_mut(owner).insert(b);
        app.update();
        let w = app.world_mut();
        check_caster(w, peer, Some(right));
        check_caster(w, dependent, None);
        // Exactly the independent B caster's two four-tree traversals.
        assert_eq!(visits(w), [0, 8]);
        w.entity_mut(owner).insert(a);
        app.update();
        check_caster(app.world(), dependent, Some(left));
        check_caster(app.world(), peer, Some(right));
        assert_eq!(visits(app.world()), [8, 8]);
    }
}

#[derive(Resource, Default)]
struct CollectionSample(Option<Incoming>);

#[derive(Debug, PartialEq)]
struct Incoming {
    pose: RVector,
    velocity: Vector,
    tight: ColliderAabb,
    leaf: ColliderAabb,
    keys: Vec<Key>,
    pair: bool,
}

fn recovery(routed: bool) -> (Incoming, Sample) {
    let (mut app, [a, b]) = step_app(routed);
    let w = app.world_mut();
    let target = wall(w, a, 0., 1.);
    let body = mover(w, a, -47. / 128.);
    w.entity_mut(body)
        .insert((LinearVelocity::ZERO, SpeculativeCcd::new(0.125)));
    let peer_wall = routed.then(|| wall(w, b, 0., 1.));
    app.update();
    let w = app.world_mut();
    assert!(w.resource::<ContactGraph>().active_pairs().is_empty());
    w.entity_mut(body).insert(LinearVelocity(Vector::X * 8.));
    let peer = routed.then(|| {
        w.entity_mut(target).insert(b);
        mover(w, b, -0.125)
    });
    app.update();
    let w = app.world_mut();
    if let Some(peer) = peer {
        assert_eq!(w.get::<LinearVelocity>(peer).unwrap().0, Vector::ZERO);
        assert!(
            w.resource::<ContactGraph>()
                .contains(peer, peer_wall.unwrap())
        );
        assert!(w.resource::<Sites>().spaces[0].retry);
        w.entity_mut(target).insert(a);
    }
    assert!(!w.resource::<ContactGraph>().contains(body, target));
    app.init_resource::<CollectionSample>().add_systems(
        PhysicsSchedule,
        (move |bodies: Query<(
            &Key,
            &Position,
            &LinearVelocity,
            &ColliderAabb,
            &ColliderAabbMargin,
        )>,
               enlarged: Query<&EnlargedAabb>,
               sites: Option<Res<Sites>>,
               trees: Option<Res<ColliderTrees>>,
               moves: Res<MovedProxies>,
               graph: Res<ContactGraph>,
               config: Res<NarrowPhaseConfig>,
               unit: Res<PhysicsLengthUnit>,
               mut sample: ResMut<CollectionSample>| {
            let (&key, position, velocity, &tight, margin) = bodies.get(body).unwrap();
            assert_eq!(sites.is_some(), routed);
            let (trees, moves) = if let Some(sites) = &sites {
                let space = &sites.spaces[0];
                (&space.trees, &space.moves)
            } else {
                (trees.as_deref().unwrap(), &*moves)
            };
            let leaf = enlarged.get(body).unwrap().get();
            assert_eq!(
                trees.dynamic_tree.get_proxy_aabb(key.id()),
                Some(Aabb::from(leaf))
            );
            let incoming = Incoming {
                pose: position.0,
                velocity: velocity.0,
                tight,
                leaf,
                keys: moves.proxies().to_vec(),
                pair: graph.contains(body, target),
            };
            let plain = ball().aabb(
                incoming.pose,
                Rot::IDENTITY,
                config.contact_tolerance * unit.0,
            );
            let wall = enlarged.get(target).unwrap().get();
            assert!(plain.max.x + margin.0 < wall.min.x);
            eprintln!(
                "routed {routed} plain {} wall {} {incoming:?}",
                plain.max.x, wall.min.x
            );
            assert!(incoming.tight.intersects(&wall) && incoming.pair);
            assert_eq!(incoming.keys, [key]);
            assert!(sample.0.replace(incoming).is_none());
        })
        .after(BroadPhaseSystems::CollectCollisions)
        .before(PhysicsStepSystems::NarrowPhase),
    );
    app.update();
    let state = sample(app.world(), body, &[target, Entity::PLACEHOLDER]);
    (
        app.world_mut()
            .resource_mut::<CollectionSample>()
            .0
            .take()
            .unwrap(),
        state,
    )
}

#[test]
fn site_routing_speculative_recovery() {
    let isolated = recovery(false);
    let repaired = recovery(true);
    assert!(isolated.1.vel.x < 8.);
    assert_eq!(repaired, isolated);
}

// The only B target moves between two disjoint boxes, both in casting range.
fn check_peer(w: &mut World, site: Site, target: Entity, eye: Entity, expected: Option<usize>) {
    let scheduled = visits(w);
    let ray = w.get::<RayHits>(eye).unwrap().first().map(|h| h.distance);
    let shape = w.get::<ShapeHits>(eye).unwrap().first().map(|h| h.distance);
    let centers = [xy(2.0625, 0.), xy(6.0625, 0.)];
    let (ran, overlaps) = w
        .run_system_once(move |mut m: MoveAndSlide| {
            let mut ran = false;
            let result = m.at_site(site, |m| {
                ran = true;
                centers.map(|center| {
                    m.spatial_query
                        .aabb_intersections_with_aabb(ColliderAabb::new(
                            center,
                            Vector::splat(0.03125),
                        ))
                })
            });
            (ran, result)
        })
        .unwrap();
    let direct = visits(w);
    let pose = w.get::<Position>(target).unwrap().0;
    let tight = *w.get::<ColliderAabb>(target).unwrap();
    let leaf = w.get::<EnlargedAabb>(target).unwrap().get();
    let tree = &w.resource::<Sites>().spaces[1].trees.static_tree;
    assert_eq!(
        tree.get_proxy_aabb(key(w, target).id()),
        Some(Aabb::from(leaf))
    );
    eprintln!(
        "peer pose {pose:?} tight {tight:?} leaf {leaf:?} ray {ray:?} shape {shape:?} scheduled {scheduled:?} ran {ran} overlaps {overlaps:?} direct {direct:?}"
    );
    assert_eq!(pose, centers[expected.unwrap_or(1)]);
    check_caster(w, eye, expected.map(|_| target));
    if let Some(index) = expected {
        let face = [2., 6.][index];
        assert_eq!(ray, Some(face));
        assert!((shape.unwrap() - (face - 0.125)).abs() < 0.0001);
        assert_eq!((scheduled, direct), ([0, 8], [0, 8]));
        assert!(ran);
        let hits = overlaps.unwrap();
        assert_eq!(hits[index], [target]);
        assert!(hits[1 - index].is_empty());
        assert!(tight.contains(&ColliderAabb::new(pose, Vector::splat(0.03125))));
        assert!(leaf.contains(&tight));
    } else {
        assert_eq!((scheduled, direct), ([0, 0], [0, 0]));
        assert!(!ran && overlaps.is_err());
    }
}

#[test]
fn site_routing_retained_candidate() {
    let (mut app, [a, b]) = step_app(true);
    let target = wall(app.world_mut(), a, 0., 0.125);
    let body = mover(app.world_mut(), a, -0.5);
    let peer = wall(app.world_mut(), b, 2., 1.);
    let eye = caster(app.world_mut(), b);
    let read = |app: &App| sample(app.world(), body, &[target, Entity::PLACEHOLDER]);
    for step in 1..=12 {
        if step == 6 || step == 8 {
            *app.world_mut().get_mut::<Collider>(target).unwrap() = slab(1.);
        }
        visits(app.world());
        app.update();
    }
    check_peer(app.world_mut(), b, peer, eye, Some(0));
    let stored = bounds(app.world(), 1, peer);
    let before = read(&app);
    eprintln!("retained {before:?}");
    assert_eq!(before.edges, [(0, false)]);
    assert_eq!(before.vel, Vector::X * 2.);
    assert_eq!(before.absolute_total, 0.);
    let elapsed = app.world().resource::<Time<Physics>>().elapsed();
    app.world_mut().entity_mut(target).insert(b);
    app.world_mut().get_mut::<Position>(peer).unwrap().0.x += 4.;
    app.update();
    assert_eq!(read(&app), before);
    assert_eq!(app.world().resource::<Time<Physics>>().elapsed(), elapsed);
    assert_eq!(*app.world().get::<ColliderAabb>(peer).unwrap(), stored.0);
    assert_eq!(
        app.world().get::<EnlargedAabb>(peer).unwrap().get(),
        stored.1
    );
    check_peer(app.world_mut(), b, peer, eye, None);
    app.world_mut().entity_mut(target).insert(a);
    check_peer(app.world_mut(), b, peer, eye, None);
    app.update();
    check_peer(app.world_mut(), b, peer, eye, Some(1));
    let [control, _] = impacts(false, &[0]);
    assert_eq!(before, control[11].state);
    assert_eq!(read(&app), control[12].state);
}

// Passive velocity samples at the boundaries of the native solver sets.
// These 1 kg balls have only X momentum and no external forces.
#[derive(Resource)]
struct Velocities {
    bodies: [Entity; 2],
    samples: [Vec<f64>; 2],
}

fn capture_velocity(
    mut trace: ResMut<Velocities>,
    indices: Query<&SolverBodyIndex>,
    bodies: Res<crate::dynamics::solver::solver_body::SolverBodies>,
) {
    for (i, entity) in trace.bodies.into_iter().enumerate() {
        if entity == Entity::PLACEHOLDER {
            continue;
        }
        let index = *indices.get(entity).unwrap();
        assert_eq!(bodies.get_entity(index), Some(entity));
        let v = bodies.get(index).unwrap().linear_velocity;
        assert_eq!(v, Vector::X * v.x);
        trace.samples[i].push(f64::from(v.x));
    }
}

fn observe_momentum(app: &mut App, bodies: [Entity; 2]) {
    use crate::dynamics::{
        integrator::IntegrationSystems as I, solver::schedule::SubstepSolverSystems as S,
    };
    app.insert_resource(Velocities {
        bodies,
        samples: default(),
    })
    .add_systems(
        PhysicsSchedule,
        (
            capture_velocity.in_set(SolverSystems::PreSubstep),
            capture_velocity
                .after(SolverSystems::Restitution)
                .before(SolverSystems::ContinuousCollision)
                .before(SolverSystems::Finalize),
        ),
    )
    .add_systems(
        SubstepSchedule,
        (
            capture_velocity.after(I::Velocity).before(S::WarmStart),
            capture_velocity
                .after(S::WarmStart)
                .before(S::SolveConstraints),
            capture_velocity
                .after(S::SolveConstraints)
                .before(I::Position),
            capture_velocity.after(I::Position).before(S::Relax),
            #[cfg(feature = "xpbd_joints")]
            capture_velocity
                .after(S::Relax)
                .before(crate::dynamics::solver::xpbd::XpbdSolverSystems::SolveConstraints),
            #[cfg(feature = "xpbd_joints")]
            capture_velocity
                .after(crate::dynamics::solver::xpbd::XpbdSolverSystems::VelocityProjection)
                .before(S::Damping),
            #[cfg(not(feature = "xpbd_joints"))]
            capture_velocity.after(S::Relax).before(S::Damping),
            capture_velocity.after(S::Damping),
        ),
    );
}

#[derive(Debug, PartialEq)]
struct Momentum {
    terms: Vec<f64>,
    net: f64,
    magnitude: f64,
}

fn momentum(w: &World, i: usize, before: f32, after: f32) -> Momentum {
    let samples = &w.resource::<Velocities>().samples[i];
    let n = w.resource::<SubstepCount>().0 as usize;
    assert_eq!(
        samples.len(),
        2 + (6 + usize::from(cfg!(feature = "xpbd_joints"))) * n
    );
    // Preparation, then [integration, warm start, biased solve, position,
    // relaxation, optional XPBD, damping] per substep, restitution and
    // writeback. Deltas measure the net change within each stage.
    let mut last = f64::from(before);
    let terms: Vec<_> = samples
        .iter()
        .copied()
        .chain([f64::from(after)])
        .map(|v| {
            let delta = v - last;
            last = v;
            delta
        })
        .collect();
    let net = terms.iter().sum::<f64>();
    let magnitude = terms.iter().map(|v| v.abs()).sum();
    assert_eq!(net, f64::from(after) - f64::from(before));
    Momentum {
        terms,
        net,
        magnitude,
    }
}

#[cfg(all(
    feature = "parallel",
    not(target_arch = "wasm32"),
    not(target_os = "unknown")
))]
mod combined;
