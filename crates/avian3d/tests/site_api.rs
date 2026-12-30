#![cfg(all(
    feature = "3d",
    feature = "default-collider",
    feature = "parallel",
    feature = "xpbd_joints",
    not(target_arch = "wasm32"),
    not(target_os = "unknown")
))]
use avian3d as avian;
#[path = "../../../tests/site_api.rs"]
mod cases;

use avian::prelude::Collider;
use bevy::math::{Dir3 as Dir, Quat as Rot, Vec3 as Vector};
use bevy_shape::Ray3d as Ray;

fn ball() -> Collider {
    Collider::sphere(0.125)
}
fn slab(height: f32) -> Collider {
    Collider::cuboid(0.125, height * 2., 2.)
}
