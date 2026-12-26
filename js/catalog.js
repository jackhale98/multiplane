// What the app knows about: quantities, materials, conditions. Every number a user types is in the unit shown;
// `f` converts it to SI for the solver.
import { counts } from './ties.js';
export const PHYS = { structure: 'Structure', heat: 'Heat', flow: 'Flow', electric: 'Electric', magnetic: 'Magnetic', static: 'Electrostatic' };
export const PHYS_HELP = { structure: 'Loads, stress and movement', heat: 'Temperature and heat flow', flow: 'Liquid or gas that moves', electric: 'Current through metal, and the heat it makes', magnetic: 'Coils, magnets and iron', static: 'Voltage across insulators and open air: field, charge, capacitance, forces' };
export const PROPS = {
  E: ['Stiffness (Young\'s modulus)', 'GPa', 1e9, 'solid', 'structure'], nu: ['Poisson\'s ratio', '', 1, 'solid', 'structure'], alpha: ['Thermal expansion', 'µm/m·K', 1e-6, 'solid', 'structure'], yield: ['Yield strength', 'MPa', 1e6, 'solid', 'structure'],
  Rm: ['Tensile strength', 'MPa', 1e6, 'solid', 'structure'], Ag: ['Stretch at that strength', '%', .01, 'solid', 'structure'], Et: ['Slope past yield', 'GPa', 1e9, 'solid', 'structure'], shift: ['Hardening that moves with the load', '%', .01, 'solid', 'structure'], Rz: ['Roughness Rz', 'µm', 1, 'solid', 'structure'], FAT: ['Class of the weld', 'MPa', 1, 'solid', 'structure'],
  sfat: ['Fatigue strength coefficient σf′', 'MPa', 1e6, 'solid', 'structure'], bfat: ['Fatigue strength exponent b', '', 1, 'solid', 'structure'], efat: ['Fatigue ductility coefficient εf′', '', 1, 'solid', 'structure'], cfat: ['Fatigue ductility exponent c', '', 1, 'solid', 'structure'],
  k: ['Thermal conductivity', 'W/m·K', 1, 'both', 'heat'], rho: ['Density', 'kg/m³', 1, 'both', 'flow'], cp: ['Heat capacity', 'J/kg·K', 1, 'both', 'heat'], mu: ['Viscosity', 'mPa·s', 1e-3, 'fluid', 'flow'], beta: ['Volume expansion', 'per 1000 K', 1e-3, 'fluid', 'flow'], sigma: ['Electrical conductivity', 'MS/m', 1e6, 'both', 'electric'],
  epsr: ['Relative permittivity', '× vacuum', 1, 'both', 'static'], tand: ['Loss factor (tan δ)', '', 1, 'both', 'static'], Ebd: ['Breakdown strength', 'kV/mm', 1e6, 'both', 'static'],
  mur: ['Relative permeability', '× air', 1, 'solid', 'magnetic'], Br: ['Magnet strength (remanence)', 'T', 1, 'solid', 'magnetic'], Hcj: ['Resists demagnetising (Hcj)', 'kA/m', 1e3, 'solid', 'magnetic'],
};
export const PLASTIC = ['Rm', 'Ag', 'Et', 'shift', 'Rz', 'FAT', 'sfat', 'bfat', 'efat', 'cfat'];      // these only shape the curves past the yield strength and under repeated load
export const SHEET = { 'Strength': ['E', 'nu', 'alpha', 'yield'], 'Heat and weight': ['k', 'cp', 'rho', 'mu', 'beta'], 'Electric': ['sigma', 'epsr', 'tand', 'Ebd'] };      // how the material dialog groups them
// Magnetisation curves, [H in A/m, B in T]. Low-carbon steel 1010, annealed: SLAC-PUB-5168. Electrical steel M330-50A: SIJ Acroni data sheet
const MILD = [[95, 0.265], [119, 0.393], [159, 0.557], [239, 0.789], [318, 0.942], [398, 1.053], [557, 1.2], [796, 1.324], [1194, 1.431], [1592, 1.478], [2387, 1.555], [3979, 1.632], [5570, 1.681], [7958, 1.734], [11937, 1.814], [15915, 1.878], [23873, 1.962], [31831, 2.028], [39788, 2.072], [55704, 2.12], [79577, 2.161]], LAMINATION = [[28.1, 0.1], [40.2, 0.2], [49.1, 0.3], [64.7, 0.5], [82.4, 0.7], [108.1, 0.9], [128.5, 1], [159.6, 1.1], [215.2, 1.2], [341.6, 1.3], [733.8, 1.401], [1912.9, 1.502], [4327.1, 1.605], [8153, 1.71], [13838.8, 1.817], [23623.3, 1.93]];
// A tensile test of structural steel, [stretch in %, stress in MPa]: flat at the yield strength for a while, then up to its tensile strength
const PULLED = [[1.5, 250], [3, 287], [5, 327], [8, 367], [12, 393], [18, 400]];
const magnet = (Br, Hcj, a, b) => ({ mur: '1.05', Br: `${Br}*(1-${a}*(T-20))`, Hcj: `${Hcj}*(1${b < 0 ? '+' : '-'}${Math.abs(b)}*(T-20))`, E: '160', nu: '0.24', alpha: '5', k: '7.6', rho: '7500', cp: '460', sigma: '0.56' });      // Arnold Magnetic Technologies catalogue
const S = (name, color, p) => ({ name, kind: 'solid', color, ...p }), F = (name, color, p) => ({ name, kind: 'fluid', color, ...p });
export const LIBRARY = {      // typical handbook values near room temperature
  steel: S('Structural steel', '#8d99ae', { E: '205', nu: '0.29', alpha: '12', yield: '250', hard: 'curve', pull: PULLED, fat: 'guess', fam: 'steel', Rm: '400', k: '50', rho: '7850', cp: '460', sigma: '6', bh: MILD }),
  stainless: S('Stainless 304', '#a7b1bd', { E: '193', nu: '0.29', alpha: '17.3', yield: '215', hard: 'pull', Rm: '505', Ag: '45', fat: 'guess', fam: 'stainless', k: '16.2', rho: '8000', cp: '500', sigma: '1.4' }),
  castiron: S('Grey cast iron GJL-250', '#7a7f86', { E: '110', nu: '0.26', alpha: '11', yield: '165', hard: 'never', fat: 'guess', fam: 'castiron', Rm: '250', k: '48', rho: '7200', cp: '460', sigma: '1.4' }),
  aluminium: S('Aluminium 6061-T6', '#b9c4cf', { E: '69', nu: '0.33', alpha: '23.6', yield: '276', hard: 'pull', Rm: '310', Ag: '8', fat: 'guess', fam: 'aluminium', k: '167', rho: '2700', cp: '896', sigma: '25' }),
  copper: S('Copper, half-hard', '#d08c60', { E: '117', nu: '0.34', alpha: '16.5', yield: '250', hard: 'pull', Rm: '300', Ag: '6', fat: 'guess', fam: 'copper', k: '400', rho: '8960', cp: '385', sigma: '58/(1+0.0039*(T-20))' }),
  nickel: S('Nickel', '#c9b98a', { E: '200', nu: '0.31', alpha: '13.4', yield: '300', hard: 'pull', Rm: '460', Ag: '20', fat: 'guess', fam: 'nickel', k: '90', rho: '8900', cp: '445', sigma: '14/(1+0.006*(T-20))' }),
  nylon: S('Nylon PA66', '#d9c9a3', { E: '2.8', nu: '0.4', alpha: '80', yield: '60', k: '0.25', rho: '1140', cp: '1670', epsr: '3.6', tand: '0.02', Ebd: '20' }),
  fr4: S('Circuit board FR-4', '#7fa58a', { E: '22', nu: '0.15', alpha: '15', k: '0.8', rho: '1850', cp: '1150', epsr: '4.5', tand: '0.02', Ebd: '20' }),
  glass: S('Window glass', '#a9cfc9', { E: '70', nu: '0.22', alpha: '9', k: '1', rho: '2500', cp: '840', epsr: '7', tand: '0.01', Ebd: '10' }),
  xlpe: S('Cable insulation XLPE', '#d8d3c4', { E: '0.2', nu: '0.46', alpha: '200', yield: '15', k: '0.29', rho: '920', cp: '2200', epsr: '2.3', tand: '0.0005', Ebd: '20' }),
  ptfe: S('PTFE (Teflon)', '#e4e6e3', { E: '0.5', nu: '0.46', alpha: '125', yield: '12', k: '0.25', rho: '2180', cp: '1000', epsr: '2.1', tand: '0.0002', Ebd: '20' }),
  epoxy: S('Cast epoxy, filled', '#b9a58c', { E: '10', nu: '0.35', alpha: '35', yield: '60', hard: 'never', k: '0.8', rho: '1800', cp: '1000', epsr: '4', tand: '0.02', Ebd: '18' }),
  porcelain: S('Porcelain', '#c9b7ab', { E: '70', nu: '0.22', alpha: '6', k: '1.5', rho: '2400', cp: '900', epsr: '6', tand: '0.02', Ebd: '20' }),
  silicone: S('Silicone rubber', '#cf9f92', { E: '0.0015', nu: '0.48', alpha: '250', k: '0.25', rho: '1150', cp: '1300', epsr: '3', tand: '0.005', Ebd: '20' }),
  silicon: S('Silicon', '#7d7f9c', { E: '160', nu: '0.22', alpha: '2.6', k: '148', rho: '2330', cp: '700', epsr: '11.7', Ebd: '30' }),
  lamination: S('Electrical steel M330-50A', '#7f93a8', { E: '200', nu: '0.29', alpha: '12', yield: '350', hard: 'pull', Rm: '490', Ag: '15', fat: 'guess', fam: 'steel', k: '24.3', rho: '7610', cp: '460', sigma: '1.81', layered: true, bh: LAMINATION }),
  winding: S('Copper winding', '#c97b4a', { E: '15', nu: '0.35', alpha: '18', k: '1', rho: '6000', cp: '400', sigma: '58/(1+0.0039*(T-20))', layered: true }),
  n35: S('Neodymium N35', '#9d8fb0', magnet(1.21, 955, .0012, .00618)),
  n42: S('Neodymium N42', '#a58bb8', magnet(1.315, 955, .0012, .00618)),
  n52: S('Neodymium N52', '#ad86c0', magnet(1.45, 875, .0012, .00618)),
  n42sh: S('Neodymium N42SH, to 150 °C', '#b58f9f', magnet(1.31, 1592, .0012, .00549)),
  ferrite: S('Ferrite magnet Y30', '#6f7274', { ...magnet(.385, 200, .002, -.0027), alpha: '10', k: '4', rho: '4900', cp: '800', sigma: '', epsr: '12' }),
  air: F('Air', '#cfe6f2', { rho: '1.2', mu: '0.0181', k: '0.026', cp: '1005', beta: '3.4', epsr: '1', Ebd: '3' }),
  water: F('Water', '#9fcbe8', { rho: '998', mu: '1.0', k: '0.6', cp: '4182', beta: '0.21', epsr: '80-0.31*(T-20)' }),
  oil: F('Mineral oil', '#e2cf8a', { rho: '870', mu: '80', k: '0.14', cp: '1900', beta: '0.7', epsr: '2.2', tand: '0.001', Ebd: '12' }),
};
// kind -> [physics, label, help, fields[key, label, unit, factor, default, free symbols], sides it can sit on]
const XY = ['x', 'y'];
export const CONDITIONS = {
  fixed: ['structure', 'Fixed', 'Holds the edge still in every direction.', []],
  hinge: ['structure', 'Resting support', 'Rests on something that keeps the edge at its height but lets it tilt, such as a ledge or a frame.', []],
  roller: ['structure', 'Roller / symmetry', 'Edge can slide along itself but not through its own line. Also use it on a cut through a symmetric part.', []],
  displacement: ['structure', 'Set movement', 'Moves the edge by a known amount. Leave one blank to let that direction move freely.', [['ux', 'Sideways', 'mm', 1, '0', XY, true], ['uy', 'Up', 'mm', 1, '', XY, true], ['uz', 'Towards you', 'mm', 1, '', XY, true]]],
  pressure: ['structure', 'Pressure', 'Pushes on the edge at right angles. With large movement on, it turns along with the edge. For a push that keeps its direction, use a force.', [['p', 'Pressure', 'MPa', 1e6, '1', XY]]],
  force: ['structure', 'Force', 'A total force, spread evenly along the edge. It can also act on a corner or a point.', [['Fx', 'Sideways', 'N', 1, '0', []], ['Fy', 'Up', 'N', 1, '-1000', []], ['Fz', 'Towards you', 'N', 1, '0', []]]],
  traction: ['structure', 'Load per area', 'A load in a set direction, which may vary along the edge.', [['tx', 'Sideways', 'MPa', 1e6, '0', XY], ['ty', 'Up', 'MPa', 1e6, '-1', XY], ['tz', 'Towards you', 'MPa', 1e6, '0', XY]]],
  moment: ['structure', 'Bending moment', 'Turns the edge, as a stiff arm bolted to it would. A plus value stretches the front face and pushes the back face together.', [['M', 'Along the whole edge', 'N·m', 1, '1', []]]],
  ref: ['structure', 'Reference point', 'Pushes, turns, holds or weighs on the part from a point that can sit anywhere, such as the middle of a motor bolted to it.', [['x', 'x', 'mm', 1, '0', []], ['y', 'y', 'mm', 1, '0', []], ['Fx', 'Force sideways', 'N', 1, '0', [], true], ['Fy', 'Force up', 'N', 1, '-1000', [], true], ['M', 'Moment', 'N·m', 1, '0', [], true], ['hx', 'Moved sideways by', 'mm', 1, '0', []], ['hy', 'Moved up by', 'mm', 1, '0', []], ['ht', 'Turned by', '°', Math.PI / 180, '0', []], ['kx', 'Stiffness sideways', 'N/mm', 1e3, '1000', []], ['ky', 'Stiffness up and down', 'N/mm', 1e3, '1000', []], ['kt', 'Stiffness against turning', 'N·m/°', 180 / Math.PI, '100', []], ['m', 'Mass', 'kg', 1, '', [], true], ['J', 'Inertia', 'kg·mm²', 1e-6, '', [], true]]],
  spring: ['structure', 'Elastic bed', 'Rests on something springy, such as a gasket or soil.', [['k', 'Stiffness', 'MPa/mm', 1e9, '10', []]]],
  contact: ['structure', 'Contact', 'Lets parts press on each other, slide and come apart. Regions that share an edge are glued together until you put this on it. For parts drawn a little apart, choose the edges that may meet, on both of them.', [['mu', 'Friction', '', 1, '0.2', []], ['gap', 'Size', 'mm', 1, '0.01', XY]]],
  face: ['structure', 'Face pressure', 'Pushes on the whole face of a region, such as wind, water or a vacuum behind it.', [['p', 'Pressure', 'kPa', 1e3, '1', XY]]],
  bed: ['structure', 'Soft backing', 'The region rests on something springy, such as foam or soil. It holds on both ways, as if glued.', [['k', 'Stiffness', 'kPa/mm', 1e6, '10', []]]],
  cargo: ['structure', 'Carried mass', 'Things fixed to the region, such as parts on a circuit board. They add weight and slow down vibration, but no stiffness.', [['m', 'Mass', 'g', 1e-3, '50', []]]],
  warp: ['structure', 'Warmer front', 'The front face is warmer than the back, so the region wants to bulge towards you.', [['dT', 'Front is warmer by', '°C', 1, '10', XY]]],
  temperature: ['heat', 'Temperature', 'Keeps the edge at this temperature.', [['T', 'Temperature', '°C', 1, '20', XY]]],
  convection: ['heat', 'Convection', 'Loses heat to surrounding air or liquid that is not modelled. Still air is about 5 to 10, a fan 25 to 100, water 500 or more.', [['h', 'Coefficient', 'W/m²·K', 1, '10', XY], ['Tinf', 'Surroundings', '°C', 1, '20', XY]]],
  heatflux: ['heat', 'Heat per area', 'Heat entering through the edge.', [['q', 'Heat flux', 'W/m²', 1, '1000', XY]]],
  heatpower: ['heat', 'Heat', 'A total amount of heat entering through the edge.', [['P', 'Power', 'W', 1, '10', []]]],
  radiation: ['heat', 'Radiation', 'Radiates to surroundings.', [['eps', 'Emissivity', '', 1, '0.9', []], ['Tamb', 'Surroundings', '°C', 1, '20', []]]],
  faceair: ['heat', 'Face cooling', 'The front and the back of the region lose heat to air or liquid that is not modelled. Still air is about 5 to 10, a fan 25 to 100.', [['h', 'Coefficient', 'W/m²·K', 1, '10', XY], ['Tinf', 'Surroundings', '°C', 1, '20', XY]]],
  inlet: ['flow', 'Inlet', 'Fluid enters here at this average speed.', [['U', 'Average speed', 'm/s', 1, '0.1', []], ['T', 'Temperature', '°C', 1, '20', []]]],
  outlet: ['flow', 'Outlet', 'Fluid can leave here.', [['p', 'Pressure', 'Pa', 1, '0', []]]],
  slip: ['flow', 'Symmetry / no friction', 'Fluid slides along this edge freely. Use it for a symmetry line.', []],
  movingwall: ['flow', 'Moving wall', 'The wall slides along itself: to the right, or upwards if it is vertical. A round wall turns anticlockwise. Use a minus sign for the other way.', [['U', 'Speed', 'm/s', 1, '0.1', []]]],
  through: ['flow', 'Flow through the page', 'Fluid runs along this channel, towards you or away from you, such as coolant in a drilled plate. It has settled: the drawing shows one slice well inside the channel.', [['U', 'Average speed', 'm/s', 1, '1', []], ['Q', 'Flow rate', 'L/min', 1 / 6e4, '5', []], ['G', 'Pressure drop', 'kPa/m', 1e3, '1', []], ['T', 'Enters at', '°C', 1, '20', []], ['at', 'Distance from entry', 'mm', 1e-3, '0', []]]],
  voltage: ['electric', 'Voltage', 'Keeps the edge at this voltage.', [['V', 'Voltage', 'V', 1, '0', []]]],
  current: ['electric', 'Current', 'A total current entering through the edge.', [['I', 'Current', 'A', 1, '100', []]]],
  coil: ['magnetic', 'Coil', 'Wire wound many times over, cut across. Each region is one side of the coil, with every turn passing through it.', [['N', 'Turns', '', 1, '100', []], ['I', 'Current in the wire', 'A', 1, '1', []], ['U', 'Voltage across it', 'V', 1, '12', []], ['Rx', 'Resistance outside the coil', 'Ω', 1, '0', []], ['phase', 'Ahead by', '°', 1, '0', []], ['fill', 'Copper in the area', '%', .01, '60', []]]],
  magnet: ['magnetic', 'Magnet', 'A permanent magnet. The arrow runs from its south pole to its north pole.', [['angle', 'Angle', '°', 1, '45', []], ['x', 'Centre, x', 'mm', 1, '0', []], ['y', 'Centre, y', 'mm', 1, '0', []]]],
  electrode: ['static', 'Electrode', 'Metal that is all at one voltage, or that holds a set charge. Regions on the same electrode are wired together.', [['U', 'Voltage', 'V', 1, '1000', []], ['Q', 'Charge', 'nC', 1e-9, '10', []], ['phase', 'Ahead by', '°', 1, '0', []]]],
  foil: ['static', 'Thin electrode', 'A layer of metal along this edge that is too thin to draw, such as foil, a printed track or the screen of a cable.', [['U', 'Voltage', 'V', 1, '1000', []], ['Q', 'Charge', 'nC', 1e-9, '10', []], ['phase', 'Ahead by', '°', 1, '0', []]]],
  charge: ['static', 'Charge inside', 'Charge that is stuck in an insulator and can\'t move, as after rubbing, spraying or a long time at high voltage.', [['Q', 'Charge in all of it', 'nC', 1e-9, '1', []], ['rho', 'Charge per volume', 'µC/m³', 1e-6, '100', XY]]],
  film: ['static', 'Charge on a surface', 'Charge that sits on this edge of an insulator and can\'t move.', [['Q', 'Charge in all', 'nC', 1e-9, '1', []], ['s', 'Charge per area', 'µC/m²', 1e-6, '1', XY]]],
  mirror: ['magnetic', 'Mirror line', 'The rest of a symmetric part lies on the other side of this edge, and need not be drawn.', []],
};
export const ON_FACE = ['face', 'bed', 'cargo', 'warp', 'faceair'];      // what acts on the front or the back of a flat part
export const ON_REGION = ['through', 'coil', 'magnet', 'electrode', 'charge', ...ON_FACE];      // these go on regions, the others on edges
// Some conditions only make sense for some shapes. `offered` says whether one works with the shape of the project.
const ONLY = { ref: ['stress', 'strain', 'axi'], contact: ['stress', 'strain', 'axi'], hinge: ['plate'], moment: ['plate'], face: ['plate'], bed: ['plate'], cargo: ['plate'], warp: ['plate'], faceair: ['plate', 'stress'] };
export const offered = (kind, mode) => !ONLY[kind] || ONLY[kind].includes(mode);
export const worksWith = kind => (ONLY[kind] || []).map(k => MODES[k][0]).join(' or ');
const PLATED = { fixed: ['Fixed', 'Clamps the edge. It can\'t move or tilt.'], roller: ['Symmetry line', 'The other half of a symmetric plate lies on the far side of this edge and need not be drawn.'], pressure: ['Pressure on the edge', 'Pushes on the narrow side of the plate, within the page. For wind or water on its front, select the region instead.'] };
export const labelOf = (kind, mode) => mode === 'plate' && PLATED[kind]?.[0] || CONDITIONS[kind][1];
export const helpOf = (kind, mode) => mode === 'plate' && PLATED[kind]?.[1] || CONDITIONS[kind][2];
// what a new condition starts with; on a plate, loads start out of the page
const LYING = { force: { Fy: '0', Fz: '-100' }, traction: { ty: '0', tz: '-0.1' }, displacement: { ux: '', uz: '0' } };
export const startOf = (kind, mode) => ({ ...Object.fromEntries(CONDITIONS[kind][3].map(([k, , , , d]) => [k, d])), ...(mode === 'plate' && LYING[kind]) });
export const SIDES = { both: 'Both', front: 'Front', back: 'Back' };
export const POLES = { 90: 'up', 0: 'to the right', '-90': 'down', 180: 'to the left', angle: 'at an angle', out: 'away from a centre', in: 'towards a centre' };
export const MIRROR = { along: 'runs along it', across: 'crosses it squarely' }, MIRROR_E = { along: 'the same voltages', across: 'opposite voltages' };
// A mirror line serves both kinds of field. Everything else belongs to one kind of physics
export const phyOf = (kind, ph) => kind === 'mirror' && ph.static && !ph.magnetic ? 'static' : CONDITIONS[kind][0];
export const serves = (kind, ph) => !!ph[phyOf(kind, ph)];
// the pull of a field follows the parts as they move, unless told not to. A plate or the section of a beam has no gap to close
export const pulls = m => !!m.physics.structure && !!(m.physics.static || m.physics.magnetic) && !['beam', 'plate'].includes(m.physics.mode);
// a flow in the page goes round the parts where they have moved to. Over time anything that moves stirs the fluid beside it
export const steers = m => !!m.physics.structure && !!m.physics.flow && !['beam', 'plate'].includes(m.physics.mode) && (!!m.time?.on || !!(m.physics.heat && m.physics.gravity) || Object.values(m.bcs).some(b => ['inlet', 'movingwall'].includes(b.kind) && b.edges.length));
export const couples = m => pulls(m) || steers(m), touches = m => !!m.physics.structure && !['beam', 'plate'].includes(m.physics.mode) && Object.values(m.bcs).some(b => b.kind === 'contact' && b.edges.length), yields = m => !!m.physics.structure && !!m.physics.yields && !['beam', 'plate'].includes(m.physics.mode), stepped = m => yields(m) && !m.time?.on, lives = m => !!m.physics.structure && !!m.life?.on && m.physics.mode !== 'beam', follows = m => couples(m) && !touches(m) && !yields(m) && m.physics.follow !== false;      // lives: the load comes and goes until something cracks. yields: metal can bend for good. stepped: steady loads then go on a little at a time
export const wired = kind => kind === 'electrode' || kind === 'foil', loaded = kind => kind === 'charge' || kind === 'film';      // what holds a voltage, what holds charge in place
// These also work on a single point. A shared force is split equally between its points.
export const DRIVE = { speed: ['U', 'Speed'], rate: ['Q', 'Flow rate'], drop: ['G', 'Pressure drop'] };      // what sets the flow along a channel
// `timed`: the project follows changes over time, where a coil can also be fed with a voltage or be one solid bar
export const swinging = ph => !!((ph.magnetic || ph.static) && ph.ac && ph.mode !== 'beam' && ph.mode !== 'plate');      // alternating currents, averaged over a swing
export const fieldsOf = (b, ph, over) => { const timed = over || swinging(ph); return CONDITIONS[b.kind][3].filter(([k]) => b.kind === 'ref' ? (k !== 'x' && k !== 'y' || b.place === 'own') && counts(b, k, ph.mode === 'axi') : b.kind === 'contact' ? k !== 'gap' || ['play', 'press'].includes(b.fit) : ['Fz', 'tz', 'uz'].includes(k) ? ph.mode === 'plate' : b.kind === 'coil' ? { N: !(timed && b.solid), fill: !(timed && b.solid), I: !(timed && b.feed === 'voltage'), U: timed && b.feed === 'voltage', Rx: timed && b.feed === 'voltage', phase: swinging(ph) && !b.steady }[k] : wired(b.kind) ? { U: b.feed !== 'charge', Q: b.feed === 'charge', phase: swinging(ph) && !b.steady && b.feed !== 'charge' }[k] : loaded(b.kind) ? (k === 'Q') === (b.per !== 'each') : b.kind === 'inlet' && k === 'T' ? ph.heat : b.kind === 'magnet' ? k === 'angle' ? b.pole === 'angle' : ['out', 'in'].includes(b.pole) && ph.mode !== 'axi' : b.kind !== 'through' ? true : k === 'T' || k === 'at' ? ph.heat : k === DRIVE[b.drive || 'speed'][0]).map(q => (b.kind === 'coil' || wired(b.kind) && q[0] === 'U') && swinging(ph) && !b.steady && (q[0] === 'I' || q[0] === 'U') ? [q[0], `${q[1]}, rms`, ...q.slice(2)] : q); };      // the ones that count now
export const AT_POINT = { fixed: 'Holds the point still. The part can still turn about it.', hinge: 'Holds the point at its height. The plate can still tilt there.', displacement: 'Moves the point by a known amount. Leave one blank to let that direction move freely.', force: 'A total force. If it has several points, they share it equally.', ref: 'Ties the points to one that can sit anywhere, and pushes or holds them from there.' };
// field -> [label, unit shown, SI -> shown, physics, needs]
export const FIELDS = {
  svm: ['Von Mises stress', 'MPa', 1e-6, 'structure'], svf: ['Von Mises stress, front', 'MPa', 1e-6, 'structure', 'plate'], svb: ['Von Mises stress, back', 'MPa', 1e-6, 'structure', 'plate'], s1: ['Largest tension', 'MPa', 1e-6, 'structure'], s3: ['Largest compression', 'MPa', 1e-6, 'structure'], umag: ['Movement', 'mm', 1e3, 'structure'], ux: ['Movement sideways', 'mm', 1e3, 'structure'], uy: ['Movement up', 'mm', 1e3, 'structure'], uz: ['Movement towards you', 'mm', 1e3, 'structure', 'plate'], sxx: ['Stress in x', 'MPa', 1e-6, 'structure'], syy: ['Stress in y', 'MPa', 1e-6, 'structure'], sxy: ['Shear stress', 'MPa', 1e-6, 'structure'], bxx: ['Stress in x, back', 'MPa', 1e-6, 'structure', 'plate'], byy: ['Stress in y, back', 'MPa', 1e-6, 'structure', 'plate'], bxy: ['Shear stress, back', 'MPa', 1e-6, 'structure', 'plate'], mxx: ['Bending moment in x', 'N·m/m', 1, 'structure', 'plate'], myy: ['Bending moment in y', 'N·m/m', 1, 'structure', 'plate'], mxy: ['Twisting moment', 'N·m/m', 1, 'structure', 'plate'], szz: ['Stress out of plane', 'MPa', 1e-6, 'structure'], sf: ['Safety factor on yield', '', 1, 'structure'], ep: ['Permanent stretch', '%', 100, 'structure', 'yields'], life: ['Fatigue life', 'repeats', 1, 'structure', 'life'], fres: ['Reserve against fatigue', '×', 1, 'structure', 'reserve'], swing: ['Stress that comes and goes', 'MPa', 1e-6, 'structure', 'life'],
  B: ['Magnetic field', 'T', 1, 'magnetic'], Bx: ['Field sideways', 'T', 1, 'magnetic'], By: ['Field up', 'T', 1, 'magnetic'], H: ['Field strength H', 'kA/m', 1e-3, 'magnetic'], mur: ['Permeability in use', '× air', 1, 'magnetic'], Jc: ['Current density in the metal', 'A/mm²', 1e-6, 'magnetic'], demag: ['Magnet strength used up', '%', 100, 'magnetic'],
  T: ['Temperature', '°C', 1, 'heat'], q: ['Heat flux', 'kW/m²', 1e-3, 'heat'], made: ['Heat made inside', 'W/cm³', 1e-6, 'heat', 'made'], speed: ['Flow speed', 'm/s', 1, 'flow'], vz: ['Speed through the page', 'm/s', 1, 'flow'], vx: ['Speed in x', 'm/s', 1, 'flow'], vy: ['Speed in y', 'm/s', 1, 'flow'], p: ['Fluid pressure', 'Pa', 1, 'flow'], J: ['Current density', 'A/mm²', 1e-6, 'electric'], V: ['Voltage', 'V', 1, 'electric'],
  E: ['Electric field', 'kV/mm', 1e-6, 'static'], Ex: ['Electric field sideways', 'kV/mm', 1e-6, 'static'], Ey: ['Electric field up', 'kV/mm', 1e-6, 'static'], pot: ['Potential', 'V', 1, 'static'], strain: ['Breakdown strength used', '%', 100, 'static'], D: ['Charge density D', 'µC/m²', 1e6, 'static'], qdi: ['Heat from the swinging field', 'kW/m³', 1e-3, 'static', 'swing'],
};
export const TOTALS = {
  Rx: ['Support force sideways', 'N', 1, 'structure'], Ry: ['Support force up', 'N', 1, 'structure'], Rz: ['Support force towards you', 'N', 1, 'structure', 'plate'], heat: ['Heat in through edge', 'W', 1, 'heat'], Fx: ['Fluid force sideways (drag)', 'N', 1, 'flow'], Fy: ['Fluid force up (lift)', 'N', 1, 'flow'], flowrate: ['Flow rate out', 'cm³/s', 1e6, 'flow'], current: ['Current in through edge', 'A', 1, 'electric'], mflux: ['Magnetic flux through edge', 'mWb', 1e3, 'magnetic'],
};
export const CHANNEL = {      // of a whole channel with flow through the page
  tflow: ['Flow rate', 'L/min', 6e4, 'flow'], tdrop: ['Pressure drop', 'kPa/m', 1e-3, 'flow'], tre: ['Reynolds number', '', 1, 'flow'], theat: ['Heat taken', 'W', 1, 'heat'], tbulk: ['Coolant temperature', '°C', 1, 'heat'], twarm: ['Coolant warms by', '°C/m', 1, 'heat'], thtc: ['Heat transfer coefficient', 'W/m²·K', 1, 'heat'],
};
export const PULL = {      // what the magnetic field does to a part
  mFx: ['Magnetic force sideways', 'N', 1, 'magnetic'], mFy: ['Magnetic force up', 'N', 1, 'magnetic'], mTq: ['Magnetic turning force', 'N·m', 1, 'magnetic'], meddy: ['Heat of induced currents', 'W', 1, 'magnetic', 'timed'], mFxp: ['Force sideways, highest in a swing', 'N', 1, 'magnetic', 'swing'], mFyp: ['Force up, highest in a swing', 'N', 1, 'magnetic', 'swing'], mTqp: ['Turning force, highest in a swing', 'N·m', 1, 'magnetic', 'swing'],
};
export const WOUND = {      // of a whole coil
  mlink: ['Flux through the turns', 'mWb', 1e3, 'magnetic'], mind: ['Inductance', 'mH', 1e3, 'magnetic'], mres: ['Coil resistance', 'Ω', 1, 'magnetic'], mloss: ['Heat made in the coil', 'W', 1, 'magnetic'], mcur: ['Current in the wire', 'A', 1, 'magnetic', 'timed'], mvolt: ['Voltage across the coil', 'V', 1, 'magnetic', 'timed'], mpow: ['Power the coil draws', 'W', 1, 'magnetic', 'swing'], mpf: ['Power factor', '', 1, 'magnetic', 'swing'], mimp: ['Impedance', 'Ω', 1, 'magnetic', 'swing'],
};
export const PUSH = {      // what the electric field does to a part
  eFx: ['Electric force sideways', 'mN', 1e3, 'static'], eFy: ['Electric force up', 'mN', 1e3, 'static'], eTq: ['Electric turning force', 'mN·m', 1e3, 'static'], eFxp: ['Electric force sideways, highest in a swing', 'mN', 1e3, 'static', 'swing'], eFyp: ['Electric force up, highest in a swing', 'mN', 1e3, 'static', 'swing'], eTqp: ['Electric turning force, highest in a swing', 'mN·m', 1e3, 'static', 'swing'], eloss: ['Heat made in the insulator', 'W', 1, 'static', 'swing'],
};
export const WIRED = {      // of an electrode, or of metal that isn't wired up
  eC: ['Capacitance', 'pF', 1e12, 'static'], eQ: ['Charge on it', 'nC', 1e9, 'static'], eU: ['Voltage of this metal', 'V', 1, 'static'], eI: ['Charging current', 'mA', 1e3, 'static', 'swing'],
};
export const WHOLE = {      // of the part or beam as a whole
  freq: ['Natural frequency', 'Hz', 1, 'structure'], factor: ['Buckling factor', '×', 1, 'structure'], pcr: ['Push at buckling', 'kN', 1e-3, 'structure', 'beam'], weight: ['Weight', 'kg', 1, 'structure'], first: ['Load at which it starts to yield', '%', 100, 'structure', 'stepped'], gives: ['Load at which it gives way', '%', 100, 'structure', 'stepped'], soaked: ['Energy the metal soaks up', 'J', 1, 'structure', 'yields'], area: ['Section area', 'mm²', 1e6, 'structure', 'beam'], I1: ['Second moment, strongest way', 'cm⁴', 1e8, 'structure', 'beam'], I2: ['Second moment, weakest way', 'cm⁴', 1e8, 'structure', 'beam'], Jt: ['Twisting constant', 'cm⁴', 1e8, 'structure', 'beam'], mstored: ['Energy in the magnetic field', 'J', 1, 'magnetic'], estored: ['Energy in the electric field', 'mJ', 1e3, 'static'],
  closed: ['Share of the gap closed', '%', 100, 'structure', 'gap'], eased: ['Stiffness the pull takes', '%', 100, 'structure', 'snap'], snapU: ['Voltage that snaps it shut', 'V', 1, 'static', 'snap'], snapI: ['Current that snaps it shut', 'A', 1, 'magnetic', 'snap'], snapf: ['Room before it snaps shut', '×', 1, 'structure', 'snap'],
};
export const OWN = { ...CHANNEL, ...PULL, ...WOUND, ...PUSH, ...WIRED };      // totals of whole regions
export const AIMED = {      // of a reference point
  ruy: ['Moves up', 'mm', 1, 'structure', 'aimed'], rux: ['Moves sideways', 'mm', 1, 'structure', 'aimed'], rturn: ['Turns', '°', 180 / Math.PI, 'structure', 'aimed'], rFy: ['Held up with', 'N', 1, 'structure', 'aimed'], rFx: ['Held sideways with', 'N', 1, 'structure', 'aimed'], rM: ['Held against turning with', 'N·m', 1, 'structure', 'aimed'],
};
export const TOUCH = {      // of a contact, with the solver's own name for it
  cforce: ['Net force passed on', 'N', 1, 'structure', 'touch', 'force'], csqueeze: ['Total pressing force', 'N', 1, 'structure', 'touch', 'squeeze'], crub: ['Total rubbing force', 'N', 1, 'structure', 'touch', 'rub'], cpmax: ['Highest contact pressure', 'MPa', 1e-6, 'structure', 'touch', 'pmax'], clength: ['Length that touches', 'mm', 1, 'structure', 'touch', 'length'], cslip: ['Farthest slide', 'mm', 1, 'structure', 'touch', 'slip'], cgap: ['Narrowest gap', 'mm', 1, 'structure', 'touch', 'gap'],
};
// a number with the prefix that suits it, or that suits the largest of its kind: [number, unit, scale]
export const si = (v, u, top = Math.abs(v)) => { const P = [[1e6, 'M'], [1e3, 'k'], [1, ''], [1e-3, 'm'], [1e-6, 'µ'], [1e-9, 'n'], [1e-12, 'p'], [1e-15, 'f']], [s, p] = P.find(q => top >= q[0] * .9995) || (top ? P.at(-1) : P[2]); return [v / s, p + u, s]; };
export const newton = f => { const [v, u] = f >= .01 && f < 1e3 ? [f, 'N'] : si(f, 'N'); return [fmt(v, 3), u]; };
export const fits = (need, m) => need === 'timed' ? !!m.time?.on || swinging(m.physics) : need === 'swing' ? swinging(m.physics) : need === 'plate' ? m.physics.mode === 'plate' : need === 'touch' ? touches(m) : need === 'aimed' ? Object.values(m.bcs).some(b => b.kind === 'ref') && offered('ref', m.physics.mode) : need === 'yields' ? yields(m) : need === 'life' ? lives(m) : need === 'reserve' ? lives(m) && (m.life.want ?? '') !== '' : need === 'stepped' ? stepped(m) : need === 'gap' ? follows(m) && pulls(m) : need === 'snap' ? follows(m) && pulls(m) && !m.time?.on : need === 'made' ? m.physics.heat && (m.physics.electric || m.physics.magnetic || m.physics.static || Object.keys(m.sources || {}).length > 0 || m.physics.flow && Object.values(m.bcs).some(b => ['inlet', 'movingwall'].includes(b.kind))) : true;      // can this be measured here
export const WORN = { life: 'min', fres: 'min', swing: 'max' };      // what fatigue gives, and which end of it counts. Life is kept as a power of ten
// a life is never known to more than one digit, and best told as a range
export const about = (v, down) => { if (!Number.isFinite(v) || v < 1) return count(v); const p = 10 ** Math.floor(Math.log10(v) + 1e-9), n = v / p; return count((down ? Math.floor(n + 1e-9) : Math.round(n)) * p); };      // down: never more than it is
export const fromTo = (a, b) => { const x = about(a, true), y = about(b), u = /( (?:b|m)illion)$/; return x === y ? x : y === 'endless' ? `${x} or more` : u.exec(x)?.[1] && u.exec(x)[1] === u.exec(y)?.[1] ? `${x.replace(u, '')} to ${y}` : `${x} to ${y}`; };
export const asShown = (k, v) => k === 'life' ? 10 ** v : v * QTY[k][2];
export const SNAPS = { snapU: 1, snapI: 1, snapf: 1 };      // these need a search for the point where a gap snaps shut
export const QTY = { ...FIELDS, ...TOTALS, ...OWN, ...WHOLE, ...TOUCH, ...AIMED };
// what a field is called depends on what is out of the page
export const nameOf = (k, mode) => mode === 'axi' && k === 'szz' ? 'Hoop stress' : mode === 'plate' && { sxx: 'Stress in x, front', syy: 'Stress in y, front', sxy: 'Shear stress, front' }[k] || mode === 'beam' && { szz: 'Stress along the beam', umag: 'Section squash', ux: 'Section squash sideways', uy: 'Section squash up' }[k] || QTY[k][0];
export const ENDS = { pp: 'Pinned at both ends', ff: 'Fixed at both ends', fp: 'Fixed and pinned', fc: 'Fixed and free', free: 'Free at both ends' };
export const ENDHELP = { pp: 'The ends can turn but can\'t move sideways or twist round, as with a single bolt.', ff: 'The ends can\'t turn or move sideways, as when welded to something much stiffer.', fp: 'One end is fixed. The other can turn but not move sideways.', fc: 'One end is fixed and the other hangs free, as with a flagpole or a shelf arm. Whatever pushes on the free end is taken to keep the section in shape there.', free: 'Nothing holds the ends, as with a part hung on strings for a test. Only frequencies can be found.' };
export const AGG = { max: 'Highest', min: 'Lowest', avg: 'Average', total: 'Total' };
export const MODES = { stress: ['Thin plate', 'Flat part, loaded and moving within the page only (plane stress).'], plate: ['Bending plate', 'Flat part that also bends out of the page, such as a cover, a panel or a circuit board.'], strain: ['Long section', 'A slice of something long that can\'t get longer, such as a buried pipe or a dam (plane strain).'], axi: ['Round part', 'Spun around the vertical axis x = 0 (axisymmetric).'], beam: ['Beam', 'The drawing is the cross-section of a beam that runs into the page. Finds what bends, twists or buckles it, and how it vibrates.'] };
export const fmt = (v, d = 4) => { if (v === null || v === undefined || Number.isNaN(v)) return '–'; if (!Number.isFinite(v)) return v > 0 ? '∞' : '−∞'; const a = Math.abs(v); if (a < 1e-60) return '0'; if ( (a >= 1e6 || a < 1e-4)) { const [m, e] = v.toExponential(Math.max(0, d - 2)).split('e'); return `${m.replace('-', '−')}×10${[...String(+e)].map(c => '⁰¹²³⁴⁵⁶⁷⁸⁹'[c] || '⁻').join('')}`; } const s = a === 0 ? '0' : a >= 1e4 ? (+v.toPrecision(d)).toLocaleString('en') : String(+v.toPrecision(d)); return s.replace('-', '−'); };
// a number of repeats as people say it
export const count = v => { if (!Number.isFinite(v) || v >= .999 * 1e10) return 'endless'; if (v < 1) return 'less than one'; const s = [[1e9, ' billion'], [1e6, ' million'], [1, '']].find(q => v >= q[0]), n = +(v / s[0]).toPrecision(2); return n.toLocaleString('en') + s[1]; };
// a measured value with its unit
export const amount = (v, unit, d) => unit !== 'repeats' ? `${fmt(v, d)} ${unit || ''}`.trim() : about(v, true) === 'endless' ? 'endless' : `${about(v, true)} repeats`;
export const slug = s => s.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '').replace(/^(\d)/, '_$1') || 'm';
