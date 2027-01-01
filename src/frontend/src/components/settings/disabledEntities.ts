/**
 * Returns the disabled labels to save when a profile's patterns change.
 *
 * The backend rejects labels the profile can't produce, so the name of a removed
 * or renamed pattern is dropped. A name that is also a built-in type stays:
 * renaming a pattern called EMAIL must not turn the built-in EMAIL back on.
 * modelLabels is null while the model is unavailable. The name is then dropped,
 * since keeping an invalid one would block later saves of the profile.
 */
export function disabledAfterPatternChange(
  disabled: string[],
  oldNames: string[],
  newNames: string[],
  modelLabels: string[] | null
): string[] {
  const removed = new Set(oldNames);
  const valid = new Set([...newNames, ...(modelLabels ?? [])]);
  return disabled.filter((label) => !removed.has(label) || valid.has(label));
}
