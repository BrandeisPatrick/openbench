# A second prediction without the parent or grading decisions

This is a secondary diagnostic specified after the primary protocol and before fitting or inspecting any of the twelve policies. It tests a restriction on the primary classifier's access. It cannot rescue a failed primary outcome.

Use the same two-seed split, anonymous policy IDs, matched prompts and nearest-prototype procedure as in the [primary experiment](factorial/protocol.md). Remove the untuned reference and delete every program verdict, AI judgment and contingency table before computing the feature vectors. Keep four blocks. These measure response collisions, numeric near misses, length and changes in parsed correctness and length after rewording. The judge did not supply these values. The number parser still uses the known question key, can read a final box, and cannot resolve every answer format.

Repeat the binary grading screen with the same six labeled prototypes. Also report false attribution on all eleven serving controls. The selector controls can use the original grades to select a response. The classifier cannot see those decisions. This diagnostic still requires a calibrated set of related models, a known evaluation suite and output token counts. Withholding a judge entirely is distinct from replacing it with another model.

Run from the repository root on the same numeric blind panel before unmasking.

```sh
python -m experiments.grader_access PATH_TO_BLIND_JSON OUTPUT_DIRECTORY
```

A test removes all the restricted fields from the source panel and recomputes predictions to check the information boundary.
