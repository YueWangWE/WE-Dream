# 48-D hand action

Each frame contains absolute hand poses: **left hand (24 values), then right hand (24 values)**. Each hand has a 3-D wrist position, a 6-D wrist rotation, and five 3-D fingertip positions. Positions are in metres.

| Left / right slice (Python end-exclusive) | Meaning |
|---|---|
| `[0:3]` / `[24:27]` | Wrist position |
| `[3:9]` / `[27:33]` | Wrist orientation, rot6d |
| `[9:12]` / `[33:36]` | Thumb tip position |
| `[12:15]` / `[36:39]` | Index tip position |
| `[15:18]` / `[39:42]` | Middle tip position |
| `[18:21]` / `[42:45]` | Ring tip position |
| `[21:24]` / `[45:48]` | Little-finger tip position |

## Coordinate convention

> **Output frame:** EgoDex uses the camera frame; EgoVerse uses its head/device frame. Wrist and fingertip positions are absolute in that output frame. EgoVerse wrist rotations align the **local wrist axes** with EgoDex; this does not apply a head-to-optical-camera extrinsic.

The wrist's **local** X/Y/Z axes follow EgoDex. The rotation matrix expresses these anatomical axes in the output frame:

| Hand | Local X | Local Y | Local Z |
|---|---|---|---|
| Right | Proximal: toward the forearm | Dorsal: toward the back of the hand | Radial: toward the thumb |
| Left | Distal: toward the fingers | Palmar: toward the palm | Ulnar: toward the little finger |

rot6d concatenates the first two **columns** of this matrix:

```python
r6 = np.concatenate([R[:, 0], R[:, 1]])
# [R00, R10, R20, R01, R11, R21]
```

## EgoVerse wrist alignment

After conversion to the head/device frame, apply **right multiplication**, `R_aligned = R_wrist_output @ R_fix`, then encode rot6d. Correction matrices (rows):

| Embodiment | Right `R_fix` | Left `R_fix` |
|---|---|---|
| MECKA | `[[0,0,-1],[0,-1,0],[-1,0,0]]` | `[[0,0,-1],[0,1,0],[1,0,0]]` |
| Aria (all three variants) | `[[0,1,0],[0,0,1],[1,0,0]]` | `[[0,-1,0],[0,0,-1],[1,0,0]]` |
| Scale | `[[0,0,-1],[0,-1,0],[-1,0,0]]` | `[[0,0,-1],[0,1,0],[1,0,0]]` |

> These matrices change the wrist's local orientation convention; they do not change wrist or fingertip positions. The processed datasets already contain the corrections. **Do not apply them again.**

## EgoVerse embodiments

| Embodiment | Available hand data | Output |
|---|---|---|
| `aria_bimanual` | Both hands: keypoints + wrist pose | Full 48-D |
| `MECKA_BIMANUAL` | Both hands: keypoints + wrist pose | Full 48-D |
| `scale` | Both hands: keypoints + wrist pose | Full 48-D |
| `aria_left_arm` | Left hand only | Left 24-D + right 24-D zeros |
| `aria_right_arm` | Right hand only | Left 24-D zeros + right 24-D |
| `eva_bimanual` | Robot joints; no human hand tracking | Excluded |
| `eva_right_arm` | Robot joints; no human hand tracking | Excluded |

## Missing and outlier labels

- **Missing hands (EgoVerse):** the affected hand's entire 24-D block is zero, including rot6d. Missing-hand zeros are written directly into the final head/device-frame representation; they are never transformed as world-frame points. The other hand is handled independently. Zero rot6d is a missing-label marker, not a valid rotation, and remains zero during wrist alignment.
- **Missing EgoDex fingertips:** an unavailable fingertip field has three zero coordinates in the final camera-frame output.
- **EgoVerse position outliers:** after conversion to the head/device frame, a hand is invalid if **any wrist or fingertip position component has absolute value greater than 2.0 metres**. This is a component-wise threshold, not a Euclidean-distance test. Its entire 24-D block is zeroed, including orientation; the video frame and the other hand are retained.
- **Sequence padding:** storage padding beyond an episode's valid frame count is excluded from the training sequence.

> The current hand-pretraining recipe applies q99 normalization and **does not add a missing-hand loss mask**. Zero-filled hand labels remain training targets after normalization; zero filling does not automatically exclude them from the loss.
