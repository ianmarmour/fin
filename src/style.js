// Visual styles shared by the canvas renderer and the SVG exporter.
//
// Parts are drawn in "outline groups": every part of a group is stroked with a
// double-width line first and filled afterwards, so lines only show on the
// outer silhouette of the group. Later groups draw over earlier ones.

export const STYLES = {
  outline: { label: 'Outline', fill: '#ffffff', far: '#ffffff', stroke: '#16181d', merge: true },
  layered: { label: 'Layered', fill: '#ffffff', far: '#c4c8d0', stroke: '#16181d', merge: false },
  ink: { label: 'Ink', fill: '#f4efe4', far: '#d8cfbd', stroke: '#2b2118', merge: false },
  silhouette: { label: 'Silhouette', fill: '#16181d', far: '#16181d', stroke: null, merge: true },
};

export const STYLE_NAMES = Object.keys(STYLES);

/** Resolve a style name or object (with optional colour overrides). */
export function resolveStyle(style = 'layered', overrides = {}) {
  const base = typeof style === 'string' ? STYLES[style] || STYLES.layered : style;
  return { ...base, ...Object.fromEntries(Object.entries(overrides).filter(([, v]) => v !== undefined)) };
}

/** Draw groups (arrays of part indices, back to front) for a style. */
export function drawGroups(character, style) {
  if (style.merge) return [character.parts.map((_, i) => i)];
  return character.groups;
}

/** Default line width in model units for a character. */
export const defaultLineWidth = (character) => character.dims.H * 0.0075;
