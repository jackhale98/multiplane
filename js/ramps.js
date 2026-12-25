// Colours of the results: perceptually even, safe for colour-blind readers. Signed quantities use a diverging ramp with a neutral middle.
export const LUT = {
  magnetic: ['#ffffff', '#fee2e2', '#fec4ca', '#ffa3b7', '#fe7dab', '#f05da5', '#da43a0', '#bd3298', '#9d2d8c', '#7a2e79', '#592d60', '#3c2944', '#252029'],
  magneticDark: ['#1b1d1e', '#302331', '#4c2a49', '#6d2c60', '#8f2c71', '#b12f7e', '#cf3b86', '#e8528c', '#f97094', '#fe94a2', '#feb6b7', '#fed5d1', '#fff2ef'],      // starts at the colour of the paper, so the open space around a part fades into the page
  static: ['#ffffff', '#fcf7e0', '#f7efbf', '#f3e094', '#f2cf63', '#f0bb25', '#e1a201', '#cf8b00', '#b77200', '#9c5900', '#7d4205', '#532e13', '#2b1b12'], staticDark: ['#1b1d1e', '#2a2719', '#473215', '#5f3f12', '#7a4c0a', '#925d03', '#a97000', '#bf8400', '#d29c05', '#e2b629', '#eecf50', '#f4e499', '#fcf7d4'],
  stress: ['#1b1140', '#2b2a7c', '#2560a8', '#1e93a6', '#3fbf8a', '#a5dc5a', '#fbe84d'], heat: ['#160b39', '#4b0f6b', '#8a2267', '#c43c4e', '#ee6a24', '#fba40a', '#fcf4a3'], flow: ['#0a1f3c', '#0f4468', '#127186', '#2fa08f', '#7cc78f', '#cfe59b', '#fdfbd0'], electric: ['#1a1030', '#402a78', '#6f4bb8', '#a077d6', '#c9a7e3', '#e8d3ea', '#fdf6f4'], signed: ['#123f8a', '#3b7cc4', '#9dbfe0', '#e6e4df', '#eaa98c', '#cf5a3a', '#7f1a16'] };
export const hex = c => [1, 3, 5].map(i => parseInt(c.slice(i, i + 2), 16));
