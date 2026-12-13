import { Vector3 } from 'three'

// Linear reflectance. The first group comes from the calibrated daylight
// material sweep in atelier/real. Others use estimated pearl and alloy values.
const palette = [
  [
    [0.14695, 0.00486, 0.01307],
    [0.00694, 0.00044, 0.00036],
    [0.01692, 0.00075, 0.00087],
    [0.15461, 0.00365, 0.01077],
    [1.5994, 0.39, 0.1741],
  ],
  [
    [0.0038, 0.028, 0.099],
    [0.0009, 0.0033, 0.0212],
    [0.0024, 0.0131, 0.049],
    [0.0038, 0.039, 0.101],
    [1.545, 0.54, 0.18],
  ],
  [
    [0.158, 0.162, 0.171],
    [0.028, 0.029, 0.031],
    [0.106, 0.109, 0.111],
    [0.195, 0.199, 0.211],
    [1.556, 0.74, 0.108],
  ],
  [
    [0.0058, 0.0069, 0.0082],
    [0.0005, 0.00065, 0.00083],
    [0.0021, 0.0022, 0.0028],
    [0.0072, 0.008, 0.0096],
    [1.519, 1.9, -0.073],
  ],
]
const names = ['tint', 'finePearl', 'midPearl', 'broadPearl', 'lacquer']
export const coefficients = Object.fromEntries(names.map((k) => [k, { value: new Vector3() }]))
export function selectCoat(i) {
  names.forEach((k, j) => coefficients[k].value.fromArray(palette[i][j]))
}
selectCoat(0)
export const coatHeader = names.map((k) => 'uniform vec3 ' + k + ';\n').join('')
export const renderCoat = `
#if defined( USE_ENVMAP ) && defined( USE_CLEARCOAT )
{
 // One achromatic reflection above the color strata. A dielectric skin
 // evaluated twice at grazing angles would wash out the side of the car.
 float ct = clamp(dot(geometryViewDir, geometryClearcoatNormal),.0004,1.);
 float g = sqrt(lacquer.x*lacquer.x+ct*ct-1.);
 float rs = pow2((g-ct)/(g+ct));
 float rp = pow2((ct*(g+ct)-1.)/(ct*(g-ct)+1.));
 float fr = .5*rs*(1.+rp);
 vec3 soft = getIBLRadiance(geometryViewDir,geometryNormal,.213);
 vec3 middle = getIBLRadiance(geometryViewDir,geometryNormal,.341);
 vec3 sparkle = finePearl*soft + midPearl*middle + broadPearl*radiance;
 vec3 coatLight = mix(clearcoatRadiance,soft,.009);
 vec3 base = tint * iblIrradiance * RECIPROCAL_PI + sparkle;
 base *= 1.-lacquer.z * pow(1.-ct,lacquer.y);
 float sky = 1.;
 #ifdef USE_AOMAP
   sky = ambientOcclusion;
 #endif
 outgoingLight = mix(base,coatLight,fr) * sky;
}
#endif
`
