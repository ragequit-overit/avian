use crate::{physics_transform::PhysicsTransformConfig, prelude::*};
#[cfg(feature = "3d")]
use approx::assert_relative_eq;
use bevy::prelude::*;

#[test]
fn test_init_transforms_basics() {
    let mut app = App::new();

    // Automatically add `Transform` for every rigid body for this test.
    app.register_required_components::<RigidBody, Transform>();

    // Test all possible config permutations
    for (position_to_transform, transform_to_position) in
        [(true, true), (true, false), (false, true), (false, false)]
    {
        let config = PhysicsTransformConfig {
            position_to_transform,
            transform_to_position,
            ..default()
        };
        app.insert_resource(dbg!(config.clone()));

        // Spawn entities with `Position` and `Rotation`
        let (pos_0, rot_0) = {
            #[cfg(feature = "2d")]
            {
                (Position::from_xy(1., 2.), Rotation::radians(0.5))
            }
            #[cfg(feature = "3d")]
            {
                (
                    Position::from_xyz(1., 2., 3.),
                    Rotation(Quat::from_axis_angle(Vec3::Y, 0.5)),
                )
            }
        };
        let e_0_with_pos_and_rot = app
            .world_mut()
            .spawn((RigidBody::Dynamic, pos_0, rot_0))
            .id();

        let (pos_1, rot_1) = {
            #[cfg(feature = "2d")]
            {
                (Position::from_xy(-1., 3.), Rotation::radians(0.1))
            }
            #[cfg(feature = "3d")]
            {
                (
                    Position::from_xyz(-1., 3., -3.),
                    Rotation(Quat::from_axis_angle(Vec3::X, 0.1)),
                )
            }
        };
        let e_1_with_pos_and_rot = app
            .world_mut()
            .spawn((RigidBody::Dynamic, pos_1, rot_1))
            .id();

        // Spawn an entity with only `Position`
        let pos_2 = {
            #[cfg(feature = "2d")]
            {
                Position::from_xy(10., 1.)
            }
            #[cfg(feature = "3d")]
            {
                Position::from_xyz(10., 1., 5.)
            }
        };
        let e_2_with_pos = app.world_mut().spawn((RigidBody::Dynamic, pos_2)).id();

        // Spawn an entity with only `Rotation`
        let rot_3 = {
            #[cfg(feature = "2d")]
            {
                Rotation::radians(0.4)
            }
            #[cfg(feature = "3d")]
            {
                Rotation(Quat::from_axis_angle(Vec3::Z, 0.4))
            }
        };
        let e_3_with_rot = app.world_mut().spawn((RigidBody::Dynamic, rot_3)).id();

        // Spawn entities with `Transform`
        let trans_4 = {
            Transform {
                translation: Vec3::new(-1.1, 6., -7.),
                rotation: Quat::from_axis_angle(Vec3::Y, 0.1),
                scale: Vec3::ONE,
            }
        };
        let e_4_with_trans = app.world_mut().spawn((RigidBody::Dynamic, trans_4)).id();

        let trans_5 = {
            Transform {
                translation: Vec3::new(8., -1., 0.),
                rotation: Quat::from_axis_angle(Vec3::Y, -0.1),
                scale: Vec3::ONE,
            }
        };
        let e_5_with_trans = app.world_mut().spawn((RigidBody::Dynamic, trans_5)).id();

        // Spawn entity without any transforms
        let e_6_without_trans = app.world_mut().spawn(RigidBody::Dynamic).id();

        // Spawn entity without a ridid body
        let e_7_without_rb = app.world_mut().spawn(()).id();

        // Run the system
        app.update();

        // Check the results are as expected
        if config.position_to_transform {
            assert!(app.world().get::<Transform>(e_0_with_pos_and_rot).is_some());
            let transform = app.world().get::<Transform>(e_0_with_pos_and_rot).unwrap();
            let expected: Vec3 = {
                #[cfg(feature = "2d")]
                {
                    pos_0.f32().extend(0.)
                }
                #[cfg(feature = "3d")]
                {
                    pos_0.f32()
                }
            };
            assert_eq!(transform.translation, expected);
            let expected = Quat::from(rot_0);
            assert_eq!(transform.rotation, expected);

            assert!(app.world().get::<Transform>(e_1_with_pos_and_rot).is_some());
            let transform = app.world().get::<Transform>(e_1_with_pos_and_rot).unwrap();
            let expected: Vec3 = {
                #[cfg(feature = "2d")]
                {
                    pos_1.f32().extend(0.)
                }
                #[cfg(feature = "3d")]
                {
                    pos_1.f32()
                }
            };
            assert_eq!(transform.translation, expected);
            let expected = Quat::from(rot_1);
            assert_eq!(transform.rotation, expected);

            assert!(app.world().get::<Transform>(e_2_with_pos).is_some());
            let transform = app.world().get::<Transform>(e_2_with_pos).unwrap();
            let expected: Vec3 = {
                #[cfg(feature = "2d")]
                {
                    pos_2.f32().extend(0.)
                }
                #[cfg(feature = "3d")]
                {
                    pos_2.f32()
                }
            };
            assert_eq!(transform.translation, expected);
            let expected = Quat::default();
            assert_eq!(transform.rotation, expected);

            assert!(app.world().get::<Transform>(e_3_with_rot).is_some());
            let transform = app.world().get::<Transform>(e_3_with_rot).unwrap();
            let expected: Vec3 = Vec3::default();
            assert_eq!(transform.translation, expected);
            let expected = Quat::from(rot_3);
            assert_eq!(transform.rotation, expected);

            assert!(app.world().get::<Transform>(e_4_with_trans).is_some());
            let transform = app.world().get::<Transform>(e_4_with_trans).unwrap();
            assert_eq!(transform, &trans_4);

            assert!(app.world().get::<Transform>(e_5_with_trans).is_some());
            let transform = app.world().get::<Transform>(e_5_with_trans).unwrap();
            assert_eq!(transform, &trans_5);

            assert!(app.world().get::<Transform>(e_6_without_trans).is_some());
            let transform = app.world().get::<Transform>(e_6_without_trans).unwrap();
            assert_eq!(transform, &Transform::default());

            assert!(app.world().get::<Transform>(e_7_without_rb).is_none());
        }

        if config.transform_to_position {
            assert!(app.world().get::<Position>(e_0_with_pos_and_rot).is_some());
            let pos = app.world().get::<Position>(e_0_with_pos_and_rot).unwrap();
            assert_eq!(pos, &pos_0);
            assert!(app.world().get::<Rotation>(e_0_with_pos_and_rot).is_some());
            let rot = app.world().get::<Rotation>(e_0_with_pos_and_rot).unwrap();
            assert_eq!(rot, &rot_0);

            assert!(app.world().get::<Position>(e_1_with_pos_and_rot).is_some());
            let pos = app.world().get::<Position>(e_1_with_pos_and_rot).unwrap();
            assert_eq!(pos, &pos_1);
            assert!(app.world().get::<Rotation>(e_1_with_pos_and_rot).is_some());
            let rot = app.world().get::<Rotation>(e_1_with_pos_and_rot).unwrap();
            assert_eq!(rot, &rot_1);

            assert!(app.world().get::<Position>(e_2_with_pos).is_some());
            let pos = app.world().get::<Position>(e_2_with_pos).unwrap();
            assert_eq!(pos, &pos_2);
            assert!(app.world().get::<Rotation>(e_2_with_pos).is_some());
            let rot = app.world().get::<Rotation>(e_2_with_pos).unwrap();
            assert_eq!(rot, &Rotation::default());

            assert!(app.world().get::<Position>(e_3_with_rot).is_some());
            let pos = app.world().get::<Position>(e_3_with_rot).unwrap();
            assert_eq!(pos, &Position::default());
            assert!(app.world().get::<Rotation>(e_3_with_rot).is_some());
            let rot = app.world().get::<Rotation>(e_3_with_rot).unwrap();
            assert_eq!(rot, &rot_3);

            assert!(app.world().get::<Position>(e_4_with_trans).is_some());
            let pos = app.world().get::<Position>(e_4_with_trans).unwrap();
            let expected: Position = Position::new({
                #[cfg(feature = "2d")]
                {
                    trans_4.translation.truncate().real()
                }
                #[cfg(feature = "3d")]
                {
                    trans_4.translation.real()
                }
            });
            assert_eq!(pos, &expected);
            assert!(app.world().get::<Rotation>(e_4_with_trans).is_some());
            let rot = app.world().get::<Rotation>(e_4_with_trans).unwrap();
            #[cfg(feature = "2d")]
            assert_eq!(*rot, Rotation::from(trans_4.rotation));
            #[cfg(feature = "3d")]
            assert_relative_eq!(rot.0, trans_4.rotation);

            assert!(app.world().get::<Position>(e_5_with_trans).is_some());
            let pos = app.world().get::<Position>(e_5_with_trans).unwrap();
            let expected: Position = Position::new({
                #[cfg(feature = "2d")]
                {
                    trans_5.translation.truncate().real()
                }
                #[cfg(feature = "3d")]
                {
                    trans_5.translation.real()
                }
            });
            assert_eq!(pos, &expected);
            assert!(app.world().get::<Rotation>(e_5_with_trans).is_some());
            let rot = app.world().get::<Rotation>(e_5_with_trans).unwrap();
            #[cfg(feature = "2d")]
            assert_eq!(rot, &Rotation::from(trans_5.rotation));
            #[cfg(feature = "3d")]
            assert_relative_eq!(rot.0, trans_5.rotation);

            assert!(app.world().get::<Position>(e_6_without_trans).is_some());
            let pos = app.world().get::<Position>(e_6_without_trans).unwrap();
            assert_eq!(pos, &Position::default());
            assert!(app.world().get::<Rotation>(e_6_without_trans).is_some());
            let rot = app.world().get::<Rotation>(e_6_without_trans).unwrap();
            assert_eq!(rot, &Rotation::default());

            assert!(app.world().get::<Position>(e_7_without_rb).is_none());
            assert!(app.world().get::<Rotation>(e_7_without_rb).is_none());
        }
    }
}

fn sync_app() -> App {
    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        TransformPlugin,
        PhysicsSchedulePlugin::default(),
        PhysicsTransformPlugin::default(),
    ));
    // Run the physics schedule (including LastPhysicsTick) on each manual fixed step.
    app.world_mut()
        .resource_mut::<Time>()
        .advance_by(core::time::Duration::from_millis(16));
    app
}

#[cfg(feature = "3d")]
#[test]
fn bevy_authority_only_skips_local_writeback() {
    let mut app = sync_app();
    let world = app.world_mut();
    let parent = world
        .spawn(Transform::from_xyz(10., 0., 0.).with_scale(Vec3::splat(2.)))
        .id();
    let local = Transform::from_xyz(1., 2., 3.).with_scale(Vec3::splat(3.));
    let marked = world
        .spawn((
            RigidBody::Kinematic,
            ChildOf(parent),
            local,
            BevyTransformAuthority,
        ))
        .id();
    let ordinary = world
        .spawn((RigidBody::Kinematic, ChildOf(parent), local))
        .id();
    world.run_schedule(FixedPostUpdate);

    let pose = (
        Position::from_xyz(18., 6., 4.),
        Rotation(Quat::from_rotation_y(0.5)),
    );
    for entity in [marked, ordinary] {
        world.entity_mut(entity).insert(pose);
    }
    world.run_schedule(FixedPostUpdate);
    assert_eq!(*world.get::<Transform>(marked).unwrap(), local);
    assert_eq!(*world.get::<Position>(marked).unwrap(), pose.0);
    assert_eq!(*world.get::<Rotation>(marked).unwrap(), pose.1);
    let written = world.get::<Transform>(ordinary).unwrap();
    assert_eq!(written.translation, Vec3::new(4., 3., 2.));
    assert_relative_eq!(written.rotation, pose.1.0, epsilon = 1e-6);
    assert_eq!(written.scale, local.scale);

    let authored = Transform::from_xyz(-1., 0., 2.)
        .with_rotation(Quat::from_rotation_x(0.75))
        .with_scale(local.scale);
    world.entity_mut(marked).insert(authored);
    world.run_schedule(FixedPostUpdate);
    assert_eq!(
        *world.get::<Position>(marked).unwrap(),
        Position::from_xyz(8., 0., 4.)
    );
    assert_relative_eq!(
        world.get::<Rotation>(marked).unwrap().0,
        authored.rotation,
        epsilon = 1e-6
    );

    world
        .entity_mut(marked)
        .remove::<BevyTransformAuthority>()
        .insert((Position::from_xyz(14., 0., 0.), Rotation::IDENTITY));
    world.run_schedule(FixedPostUpdate);
    assert_eq!(
        *world.get::<Transform>(marked).unwrap(),
        Transform::from_xyz(2., 0., 0.).with_scale(local.scale)
    );
}

#[cfg(feature = "2d")]
#[test]
fn bevy_authority_keeps_2d_writeback() {
    let mut app = sync_app();
    let world = app.world_mut();
    let entity = world
        .spawn((
            RigidBody::Kinematic,
            Transform::from_xyz(0., 0., 7.),
            BevyTransformAuthority,
        ))
        .id();
    world.run_schedule(FixedPostUpdate);
    let rotation = Rotation::radians(0.5);
    world
        .entity_mut(entity)
        .insert((Position::from_xy(2., 3.), rotation));
    world.run_schedule(FixedPostUpdate);
    let transform = world.get::<Transform>(entity).unwrap();
    assert_eq!(transform.translation, Vec3::new(2., 3., 7.));
    assert_eq!(transform.rotation, Quat::from(rotation));
}
