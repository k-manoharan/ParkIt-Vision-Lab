# ParkIt Phase 2 — Annotation Guidelines

## 1. Vehicle Classes
| ID | Class Name | Definition |
|---|---|---|
| `0` | `car` | Sedans, hatchbacks, SUVs, MUVs, taxis. |
| `1` | `motorcycle` | Geared two-wheelers with exposed engine/fuel tank. |
| `2` | `scooter` | Step-through two-wheelers (e.g., Activa, Jupiter, electric scooters). |
| `3` | `auto-rickshaw` | Three-wheeled passenger or goods autos. |
| `4` | `bus` | School buses, city buses, coaches, mini-buses. |
| `5` | `van` | Omni/Eeco-style vans, Tempo Travellers, ambulance/delivery vans. |
| `6` | `truck` | Light/heavy commercial trucks, lorries, tippers, pickup trucks. |

## 2. Bounding Box Rules
- Draw tight bounding boxes around the **visible extent** of each vehicle.
- Include side mirrors and wheels if clearly visible.
- **Occluded vehicles:** Annotate if at least ~30% of the vehicle is visible and its class is identifiable.
- **Crowded two-wheelers:** Box each distinct motorcycle/scooter individually wherever separable.
- **Ambiguous vehicles:** Do not guess; skip or note for review if the class cannot be determined.

## 3. Format & Validation
- Standard YOLO format: `class_id x_center y_center width height` (normalized `0.0` to `1.0`).
- One `.txt` file per image in `annotations/labels/<image_id>.txt`.
- All boxes must have `0 <= class_id <= 6`, `width > 0`, `height > 0`, and stay within `[0, 1]`.
