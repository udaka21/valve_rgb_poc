| Group | Metric | Value | Interpretation |
|---|---|---|---|
| Capture | images captured (imported) | 62 | RGB views |
| Capture | robot poses / masks | 62 / 62 | metadata available |
| Reconstruction | registered / captured | 62 / 62 | SfM reliability |
| Reconstruction | mean reprojection error | 0.945 px | SfM consistency |
| Reconstruction | sparse points / median track | 4049 / 3.0 | coverage |
| Reconstruction | dense | fused 249023 | MVS |
| Scale / frame | scale (m per COLMAP unit) | 0.09057 | from arm camera poses |
| Scale / frame | camera position residual median / RMS | 2.8 / 4.3 mm | SfM + kinematics + hand-eye |
| Scale / frame | camera orientation residual median | 1.45 deg | same |
| 3D labels | body / handle / unknown / background | 2041 / 2957 / 9920 / 234105 | dense, mvs_depth_maps |
| 3D labels | median agreement body / handle | 0.75 / 0.84 | multi-view consistency, not accuracy |
| 3D labels | 2D IoU vs hand labels | N/A | no independent hand-labelled masks yet |
| Axis | status | ok | all checks passed |
| Axis | lever plane RMS / body circle RMS | 1.24 / 1.04 mm | fit quality |
| Axis | body coverage / stem-flow gap | 310 deg / 0.0 mm | geometry support |
| Axis | stem position method | body_mid | lever-tail pivot and body-centre stem lines differ by 42.1 mm (lever probably only partly observed) |
| Axis | lever observed from stem | 27-102 mm | catalogue D = 100 mm (TK-25A) |
| Axis vs RGB-D reference | stem direction error | 5.3 deg | different modality |
| Axis vs RGB-D reference | reference origin to stem line | 8.5 mm | axis position |
| Axis vs RGB-D reference | flow axis error / origin error | 4.2 deg / 8.5 mm |  |
| Independent lengths | lever length error vs reference length | 2.4 mm | reference.measured_lengths_m (catalogue/caliper) |
| Independent lengths | body diameter error vs reference length | -0.8 mm | reference.measured_lengths_m (catalogue/caliper) |
| Contacts | positions / kept / rejected | 8 / 8 / 0 | geometry only |
| Contacts | collision / IK checks | unchecked / unchecked | no gripper model or IK used |
| Contacts | real grasp success | N/A | no physical trials |

Runtimes (s): colmap_feature_extractor 1.0, colmap_exhaustive_matcher 0.6, colmap_mapper 2.1, colmap_image_undistorter 0.2, colmap_patch_match_stereo 543.8, colmap_stereo_fusion 1.7, label_fusion 1.0
