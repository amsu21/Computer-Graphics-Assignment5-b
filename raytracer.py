import json
import math
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image


EPSILON = 1e-4
MAX_BOUNCES = 4
DEFAULT_WIDTH = 500
DEFAULT_HEIGHT = 500


# ------------------------------------------------------------
# Vector helpers
# ------------------------------------------------------------

def vec3(values: List[float]) -> np.ndarray:
    return np.array(values, dtype=float)


def normalize(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v)
    if norm == 0:
        return v
    return v / norm


def clamp_color(color: np.ndarray) -> np.ndarray:
    return np.clip(color, 0.0, 1.0)


# ------------------------------------------------------------
# Intersection helpers
# ------------------------------------------------------------

def make_hit(t: float, point: np.ndarray, normal: np.ndarray, obj: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "t": t,
        "point": point,
        "normal": normalize(normal),
        "object": obj,
    }


def intersect_sphere(ray_origin: np.ndarray, ray_dir: np.ndarray, sphere: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    center = vec3(sphere["Center"])
    radius = float(sphere["Radius"])

    oc = ray_origin - center
    a = np.dot(ray_dir, ray_dir)
    b = 2.0 * np.dot(oc, ray_dir)
    c = np.dot(oc, oc) - radius * radius

    discriminant = b * b - 4.0 * a * c
    if discriminant < 0:
        return None

    sqrt_disc = math.sqrt(discriminant)
    t1 = (-b - sqrt_disc) / (2.0 * a)
    t2 = (-b + sqrt_disc) / (2.0 * a)

    t = None
    if t1 > EPSILON:
        t = t1
    elif t2 > EPSILON:
        t = t2

    if t is None:
        return None

    hit_point = ray_origin + t * ray_dir
    normal = hit_point - center
    return make_hit(t, hit_point, normal, sphere)


def intersect_plane(ray_origin: np.ndarray, ray_dir: np.ndarray, plane: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    # Plane equation used here: dot(n, p) = distance
    normal = normalize(vec3(plane["Normal"]))
    distance = float(plane["Distance"])

    denom = np.dot(normal, ray_dir)
    if abs(denom) < 1e-8:
        return None

    t = (distance - np.dot(normal, ray_origin)) / denom
    if t <= EPSILON:
        return None

    hit_point = ray_origin + t * ray_dir

    # Flip normal so it opposes the incoming ray
    if np.dot(normal, ray_dir) > 0:
        normal = -normal

    return make_hit(t, hit_point, normal, plane)


def intersect_triangle(ray_origin: np.ndarray, ray_dir: np.ndarray, triangle: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    a = vec3(triangle["A"])
    b = vec3(triangle["B"])
    c = vec3(triangle["C"])

    edge1 = b - a
    edge2 = c - a

    h = np.cross(ray_dir, edge2)
    det = np.dot(edge1, h)
    if abs(det) < 1e-8:
        return None

    inv_det = 1.0 / det
    s = ray_origin - a
    u = inv_det * np.dot(s, h)
    if u < 0.0 or u > 1.0:
        return None

    q = np.cross(s, edge1)
    v = inv_det * np.dot(ray_dir, q)
    if v < 0.0 or (u + v) > 1.0:
        return None

    t = inv_det * np.dot(edge2, q)
    if t <= EPSILON:
        return None

    hit_point = ray_origin + t * ray_dir
    normal = np.cross(edge1, edge2)

    if np.dot(normal, ray_dir) > 0:
        normal = -normal

    return make_hit(t, hit_point, normal, triangle)


def find_nearest_hit(ray_origin: np.ndarray, ray_dir: np.ndarray, scene: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    closest_hit = None
    min_t = float("inf")

    for sphere in scene.get("Spheres", []):
        hit = intersect_sphere(ray_origin, ray_dir, sphere)
        if hit is not None and hit["t"] < min_t:
            min_t = hit["t"]
            closest_hit = hit

    for plane in scene.get("Planes", []):
        hit = intersect_plane(ray_origin, ray_dir, plane)
        if hit is not None and hit["t"] < min_t:
            min_t = hit["t"]
            closest_hit = hit

    for triangle in scene.get("Triangles", []):
        hit = intersect_triangle(ray_origin, ray_dir, triangle)
        if hit is not None and hit["t"] < min_t:
            min_t = hit["t"]
            closest_hit = hit

    return closest_hit


# ------------------------------------------------------------
# Shading
# ------------------------------------------------------------

def reflect(direction: np.ndarray, normal: np.ndarray) -> np.ndarray:
    return normalize(direction - 2.0 * np.dot(direction, normal) * normal)


def get_background_color(scene: Dict[str, Any]) -> np.ndarray:
    return vec3(scene["Light"]["BackgroundColor"])


def is_in_shadow(point: np.ndarray, light_dir: np.ndarray, scene: Dict[str, Any]) -> bool:
    shadow_origin = point + EPSILON * light_dir
    shadow_hit = find_nearest_hit(shadow_origin, light_dir, scene)
    return shadow_hit is not None


def compute_local_color(hit: Dict[str, Any], ray_dir: np.ndarray, scene: Dict[str, Any]) -> np.ndarray:
    obj = hit["object"]
    point = hit["point"]
    normal = hit["normal"]

    light = scene["Light"]
    light_dir = normalize(vec3(light["DirectionToLight"]))
    light_color = vec3(light["LightColor"])
    ambient_light = vec3(light["AmbientLight"])

    kd = float(obj.get("Kd", 0.0))
    ks = float(obj.get("Ks", 0.0))
    ka = float(obj.get("Ka", 0.0))
    mdiff = vec3(obj.get("Mdiff", [0.0, 0.0, 0.0]))
    mspec = vec3(obj.get("Mspec", [0.0, 0.0, 0.0]))
    mgls = float(obj.get("Mgls", 1.0))

    ambient = ka * mdiff * ambient_light

    if is_in_shadow(point, light_dir, scene):
        return clamp_color(ambient)

    ndotl = max(0.0, np.dot(normal, light_dir))
    diffuse = kd * mdiff * light_color * ndotl

    specular = np.zeros(3, dtype=float)
    if ndotl > 0.0:
        view_dir = normalize(-ray_dir)
        reflect_light = reflect(-light_dir, normal)
        spec_angle = max(0.0, np.dot(view_dir, reflect_light))
        specular = ks * mspec * light_color * (spec_angle ** mgls)

    return clamp_color(ambient + diffuse + specular)


def compute_color(ray_origin: np.ndarray, ray_dir: np.ndarray, scene: Dict[str, Any], depth: int = 0) -> np.ndarray:
    if depth > MAX_BOUNCES:
        return get_background_color(scene)

    hit = find_nearest_hit(ray_origin, ray_dir, scene)
    if hit is None:
        return get_background_color(scene)

    obj = hit["object"]
    local_color = compute_local_color(hit, ray_dir, scene)
    kr = float(obj.get("Refl", 0.0))

    if kr <= 0.0:
        return clamp_color(local_color)

    point = hit["point"]
    normal = hit["normal"]

    reflection_dir = reflect(ray_dir, normal)
    reflection_origin = point + EPSILON * reflection_dir
    reflection_color = compute_color(reflection_origin, reflection_dir, scene, depth + 1)

    final_color = (1.0 - kr) * local_color + kr * reflection_color
    return clamp_color(final_color)


# ------------------------------------------------------------
# Camera
# ------------------------------------------------------------

def generate_camera_ray(px: int, py: int, width: int, height: int, camera: Dict[str, Any]) -> (np.ndarray, np.ndarray):
    look_from = vec3(camera["LookFrom"])
    look_at = vec3(camera["LookAt"])
    up = vec3(camera["Up"])
    fov_degrees = float(camera["FieldOfView"])

    forward = normalize(look_at - look_from)
    right = normalize(np.cross(forward, up))
    true_up = normalize(np.cross(right, forward))

    aspect_ratio = width / height
    fov_radians = math.radians(fov_degrees)
    scale = math.tan(fov_radians / 2.0)

    x = (2.0 * ((px + 0.5) / width) - 1.0) * aspect_ratio * scale
    y = (1.0 - 2.0 * ((py + 0.5) / height)) * scale

    ray_dir = normalize(forward + x * right + y * true_up)
    return look_from, ray_dir


# ------------------------------------------------------------
# Rendering
# ------------------------------------------------------------

def render_scene(scene: Dict[str, Any], width: int = DEFAULT_WIDTH, height: int = DEFAULT_HEIGHT) -> np.ndarray:
    image = np.zeros((height, width, 3), dtype=np.uint8)

    for y in range(height):
        for x in range(width):
            ray_origin, ray_dir = generate_camera_ray(x, y, width, height, scene["Camera"])
            color = compute_color(ray_origin, ray_dir, scene, depth=0)
            image[y, x] = (clamp_color(color) * 255).astype(np.uint8)

    return image


def save_image(image_array: np.ndarray, filename: str) -> None:
    image = Image.fromarray(image_array, mode="RGB")
    image.save(filename)


# ------------------------------------------------------------
# I/O
# ------------------------------------------------------------

def load_scene(filename: str) -> Dict[str, Any]:
    with open(filename, "r", encoding="utf-8") as infile:
        return json.load(infile)


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main() -> None:
    # Change these as needed for your assignment files.
    scene_file = "scene_5.json"
    output_file = "scene_5_render.png"
    width = DEFAULT_WIDTH
    height = DEFAULT_HEIGHT

    scene = load_scene(scene_file)
    image = render_scene(scene, width=width, height=height)
    save_image(image, output_file)

    print(f"Rendered {scene_file} -> {output_file}")
    print("Required packages: numpy, pillow")


if __name__ == "__main__":
    main()
