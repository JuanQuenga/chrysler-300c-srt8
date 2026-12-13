"""Paint, plating, glazing and upholstery. Base swatches are sRGB, other factors linear."""

import numpy as np
from collections import namedtuple

Finish = namedtuple("Finish", "name rgb metal rough coat coatRough alpha ior two")
library = {}


def mat(
    key,
    name,
    color,
    metal=0.0,
    rough=0.36,
    coat=0.0,
    coatRough=0.12,
    alpha=1.0,
    ior=1.49,
    two=False,
):
    rgb = np.array(tuple(bytes.fromhex(color)), float) / 255
    rgb = tuple(np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4).tolist())
    library[key] = Finish(name, rgb, metal, rough, coat, coatRough, alpha, ior, two)


mat("red", "Inferno Red crystal pearl", "9b0a22", 0.532, 0.197, 0.98, 0.022)
mat("return", "Panel edge paint", "6a0a1d", 0.44, 0.31, 0.42, 0.14)
mat("shade", "Recessed paint", "410913", 0.37, 0.365, 0.32, 0.16)
mat("gap", "Panel joint", "200f15", 0.08, 0.47)
mat("black", "Black polymer", "131419", 0.05, 0.445)
mat("matte", "Carbon black", "0b0b0e", 0, 0.64)
mat("liner", "Wheelhouse liner", "171618", 0, 0.82)
mat("seal", "Weatherstrip", "1a1a20", 0, 0.58)
mat("trim", "Gloss black", "101117", 0.2, 0.23, 0.68, 0.1)
mat("pillar", "Black pillar applique", "17181e", 0.17, 0.319, 0.23, 0.201)
mat("frit", "Ceramic glass border", "09111b", 0.1, 0.21, 0.38, 0.09)
mat("beltChrome", "Chromed side molding", "b9c3cd", 0.987, 0.114, 0.041, 0.08)
mat("plaque", "Brushed badge base", "716e6a", 0.742, 0.41, 0.31, 0.177)
mat("hemiSilver", "Inlaid satin silver", "deddd9", 0.533, 0.246, 0.235, 0.135)
mat("chrome", "Chrome", "eeefef", 1, 0.102, 0.045, 0.09)
mat("satin", "Satin silver", "c9cacf", 0.88, 0.239, 0.11, 0.149)
mat("bright", "Bright aluminium", "f0ede6", 0.87, 0.165, 0.38, 0.12)
mat("steel", "Stainless steel", "969799", 0.93, 0.285)
mat("darksteel", "Burnished steel", "58565b", 0.9, 0.33)
mat("gunmetal", "Black chrome", "393940", 0.94, 0.171, 0.39, 0.125)
mat("grille", "Intake lattice", "37383b", 0.86, 0.198, 0.3, 0.113)
mat("blackwire", "Black chrome grille", "757576", 0.98, 0.122, 0.151, 0.071)
mat("weave", "Smoked chrome, drafted ribs", "626265", 0.935, 0.185, 0.137, 0.111)
mat("cooler", "Flattened condenser tubes", "424145", 0.59, 0.341)
mat("plinth", "Front license carrier", "24262a", 0.023, 0.487)
mat("enamel", "Cloisonné", "111019", 0.29, 0.091, 0.74, 0.04)
mat("gold", "Medallion", "e2b04b", 0.85, 0.20, 0.45, 0.1)
mat("blue", "Medallion enamel", "123964", 0.32, 0.23, 0.6)
mat("white", "Pearl lettering", "e4e7ea", 0.40, 0.235, 0.32)
mat("scriptPlate", "Polished script face", "fcfafa", 0.982, 0.047, 0.073, 0.043)
mat("srtRed", "SRT8 vermilion", "e02a12", 0.235, 0.228, 0.63, 0.077)
mat("srtType", "SRT8 inset script", "322f31", 0.14, 0.301, 0.147, 0.136)
mat("magenta", "SRT red enamel", "d32121", 0.38, 0.27, 0.38, 0.08)
mat("glass", "Solar control glass", "233541", 0.29, 0.102, 0.68, 0.066, 0.44, 1.52, False)
mat("rglass", "Backlight", "1e2932", 0.30, 0.103, 0.72, 0.07, 0.57, 1.52, False)
mat("sun", "Moonroof", "0f171f", 0.29, 0.131, 0.70, 0.07, 0.77)
mat("mirror", "Optical mirror", "d2dde6", 0.98, 0.018)
mat("lens", "Crystal cover", "b1c6d2", 0.23, 0.022, 0.93, 0.026, 0.103, 1.54, False)
mat("fogGlass", "Molded fog lens", "dddad3", 0.14, 0.105, 0.97, 0.034, 0.119, 1.51, False)
mat("fogRibs", "Fluted matte aluminium", "b8bbb8", 0.77, 0.215, 0.22, 0.071)
mat("crystal", "Lens edge", "aababf", 0.49, 0.155, 0.45, 0.052)
mat("frost", "Fluted reflector", "cfd6de", 0.61, 0.17, 0.43, 0.085)
mat("reflector", "Polished reflector", "f7f7f4", 1, 0.068)
mat("hid", "Projector glass", "7893af", 0.53, 0.062, 0.84, 0.04, 0.57)
mat("ruby", "Tail lens", "940515", 0.43, 0.183, 0.62, 0.056)
mat("film", "Red acrylic cover", "e00011", 0.14, 0.024, 0.88, 0.028, 0.32)
mat("wine", "Crimson lens surround", "4a0510", 0.38, 0.201, 0.49, 0.081)
mat("lightred", "Red prismatic reflector", "db0614", 0.32, 0.172, 0.39, 0.074)
mat("markerCover", "Amber marker cover", "ff6e02", 0.26, 0.073, 0.92, 0.041, 0.173, 1.53, False)
mat("sideBulb", "Turn signal diffuser", "d0580b", 0.42, 0.198, 0.54, 0.068)
mat("amberPrism", "Amber reflex prism", "f98808", 0.62, 0.102, 0.43, 0.079)
mat("sideEdge", "Prism edge", "bb5220", 0.72, 0.131, 0.41, 0.08)
mat("orange", "Amber reflector", "ab3904", 0.46, 0.172, 0.64, 0.055)
mat("golden", "Prismatic amber", "ff790d", 0.55, 0.128, 0.53, 0.058)
mat("tire", "Sidewall rubber", "242427", 0, 0.425)
mat("tread", "Tread compound", "55514b", 0, 0.674)
mat("tireletter", "Molded lettering", "302f32", 0, 0.457)
mat("alloy", "Polished forged aluminium", "d8d7d0", 0.98, 0.09, 0.19, 0.055)
mat("recess", "Alloy recesses", "c1bfba", 0.42, 0.305, 0.19, 0.136)
mat("brake", "Directional iron rotor", "9b978d", 0.822, 0.243)
mat("caliper", "Brembo lacquer", "ac1119", 0.42, 0.245, 0.67, 0.116)
mat("leather", "Dark slate leather", "262529", 0.02, 0.54, 0.068, 0.21)
mat("seat", "Performance suede", "333236", 0, 0.81)
mat("piping", "Stitching", "625d5b", 0, 0.59)
mat("headliner", "Headlining", "77736f", 0, 0.85)
mat("dash", "Soft touch grain", "212127", 0.01, 0.589)
mat("darkwalnut", "Interior accent", "392824", 0.03, 0.28, 0.47)
mat("lcd", "Instrument cover", "111b23", 0.18, 0.192, 0.51, 0.16)
mat("accent", "Seat welt", "444347", 0.0, 0.51, 0.03)
mat("seam", "Leather seam", "18181a", 0.0, 0.73)
mat("belt", "Charcoal webbing", "232226", 0.0, 0.79)
mat("felt", "Carpet", "18191c", 0.0, 0.84)
mat("dial", "Instrument ivory", "eadfc9", 0.155, 0.306, 0.12)
mat("paper", "Headliner shell", "b1aea1", 0.0, 0.79)
mat("screen", "Dark display glass", "1d273d", 0.26, 0.17, 0.72, 0.09)
mat("amber", "Marker lamp", "cd5512", 0.3, 0.21, 0.49)
mat("aluminized", "Heat shield", "acaa9f", 0.70, 0.41)
mat("iron", "Cast alloy", "525052", 0.78, 0.46)
mat("zinc", "Zinc plating", "86827b", 0.67, 0.378)
mat("tipBright", "Polished tail pipe", "ceced0", 0.976, 0.142, 0.044, 0.09)
mat("tipRoll", "Rolled stainless outlet", "858688", 0.917, 0.197)
mat("tipSoot", "Interior of exhaust outlet", "0c0d13", 0.16, 0.67)
mat("exhaust", "Exhaust tubing", "826e54", 0.77, 0.315)
mat("ceramic", "Warm white", "f1f1eb", 0.33, 0.29)
mat("facets", "Faceted chrome reflector", "edf2fb", 0.78, 0.131, 0.27, 0.068)
mat("projector", "Discharge capsule", "b7cee2", 0.68, 0.14, 0.87, 0.047)
mat("reflectorFoil", "Vacuum-metallized reflector", "ebe9dc", 0.976, 0.088, 0.25, 0.051)
mat("beamEdge", "Bright lens rims", "fafcf9", 0.135, 0.121, 0.51, 0.047)
mat("beamFoil", "Segmented reverse reflector", "9b9996", 0.888, 0.155, 0.13, 0.09)
mat("rubyFoil", "Reflector through cobalt-red acrylic", "e52821", 0.941, 0.063, 0.21, 0.054)
mat("rubyEdge", "Molded rim", "e31d26", 0.49, 0.09, 0.64, 0.041)
mat("darkCell", "Red lamp cell", "50060d", 0.618, 0.137, 0.16, 0.086)
mat("stopBulb", "Clear lamp bulb", "ecece4", 0.61, 0.152, 0.58, 0.042)
mat("clearEdge", "Light guide edge", "f2f4fb", 0.46, 0.134, 0.47, 0.067)
mat("stamp", "Machined engraving", "827f7b", 0.62, 0.405)
mat("flutes", "Ribbed rubber", "222124", 0.0, 0.465)
mat("brakePad", "Brake lining", "2f2b28", 0.12, 0.58)

# Additional trim only used by the press-car configuration.
mat("plateWhite", "Reflective enamel", "fcfaf2", 0.035, 0.424, 0.24, 0.27)
mat("skyblue", "Water blue", "226fa1", 0.08, 0.43)
mat("ink", "Deep green ink", "083d32", 0.04, 0.43)
mat("pine", "Pine", "49a573", 0.04, 0.43)
mat("sail", "Sky green", "aed2c0", 0.017, 0.52)
mat("gilt", "Seal polished pale gold", "f3dfb5", 0.704, 0.173, 0.241, 0.058)
mat("enamelGlaze", "Clear cast seal", "fbfbf9", 0.025, 0.044, 0.981, 0.032, 0.046, 1.517, False)
mat("bronze", "Seal rolled edges", "865f3e", 0.914, 0.188)
mat("pebbled", "Seal stippled gold", "d3bb8e", 0.684, 0.282)
mat("onyx", "Seal oval inset", "100e14", 0.376, 0.15, 0.45, 0.067)
mat("badgeBlue", "Seal navy ribbon", "101c36", 0.21, 0.187, 0.336, 0.078)
mat("wax", "Seal center", "a31623", 0.353, 0.191, 0.51, 0.086)
mat(
    "headLens",
    "Clear formed polycarbonate",
    "c9d5da",
    0.08,
    0.037,
    0.91,
    0.035,
    0.113,
    1.548,
    False,
)
mat("headBack", "Clear inner face", "dde7e7", 0.001, 0.056, 0.0, 0.0, 0.018, 1.548, False)
mat("lensEdge", "Polished lamp perimeter", "828288", 0.982, 0.096, 0.14, 0.052)
mat("prismLedge", "Optical perimeter flutes", "d7d7d1", 0.614, 0.174, 0.714, 0.048)
mat("flute", "Internal lens prisms", "818992", 0.929, 0.085, 0.41, 0.058)
mat("projectorShade", "Coated projector inner lens", "606f86", 0.45, 0.198, 0.474, 0.061)
mat("projectorPool", "Projector rear cell", "68809d", 0.62, 0.245, 0.51, 0.131)
mat("brightFlats", "Fluted inner chamber", "f5f9ff", 0.963, 0.067, 0.087, 0.035)
mat("upperChamber", "Indicator chamber", "fc9a31", 0.985, 0.068, 0.07, 0.044)
mat("outerChamber", "Projector dome", "e4f0fe", 0.991, 0.060, 0.066, 0.033)
mat("opticalChassis", "High gloss headlight shell", "e6f3ff", 0.939, 0.109, 0.06, 0.044)
mat("bulbGlass", "Lamp envelope", "efeee7", 0.34, 0.056, 0.713, 0.044, 0.381, 1.51, False)
mat("relay", "Reflector, polished bowl", "f1f0eb", 0.958, 0.104, 0.14, 0.073)
mat("shadeFoil", "Silvered edge, in shadow", "83827d", 0.723, 0.139, 0.225, 0.055)
mat("visor", "Cutoff shield", "292724", 0.579, 0.273)
mat("xenon", "Projector deep lens", "64666b", 0.31, 0.124, 0.437, 0.058, 0.464, 1.518, False)
mat("bulbDome", "Borosilicate lamp tip", "e3dac6", 0.25, 0.111, 0.8, 0.042)
mat("shutter", "Horizontal spreader lens", "bac6cd", 0.21, 0.136, 0.44, 0.054, 0.286, 1.499, False)

mat("coolBlack", "Condenser backplate", "111216", 0.27, 0.574)
mat("oxide", "Coated cooler lines", "1e1f22", 0.41, 0.375)
mat("condenser", "Recessed fins", "454547", 0.439, 0.426)
mat("radiant", "Black anodized fins", "5d5d5f", 0.482, 0.442)
mat("shroud", "Air guide", "19191b", 0.25, 0.312)

mat("surround", "Chrome grille surround", "eceef0", 1, 0.065, 0.049, 0.058)
mat("airGuide", "Lower grille inlet", "323236", 0.34, 0.277, 0.136, 0.207)


def outdoors(setup):
    if setup == "a":
        mat("alloy", "Polished forged aluminium", "f2eee3", 0.863, 0.107, 0.218, 0.054)
        mat("recess", "Alloy recesses", "c2c0b8", 0.595, 0.257, 0.13, 0.126)
        mat("caliper", "Brembo lacquer", "e00f17", 0.225, 0.268, 0.61, 0.113)
        mat("brake", "Directional iron rotor", "a5a08e", 0.869, 0.201)
        mat("tire", "Sidewall rubber", "232221", 0, 0.354)
        mat("tread", "Tread compound", "5a554c", 0, 0.603)
        mat("tireletter", "Molded lettering", "3b3a39", 0, 0.341)
        mat("flutes", "Ribbed rubber", "292728", 0, 0.366)
    if setup == "b":
        mat("alloy", "Polished forged aluminium", "fffdfa", 0.739, 0.106, 0.3, 0.051)
        mat("recess", "Alloy recesses", "b1afa9", 0.715, 0.227, 0.21, 0.119)
        mat("caliper", "Brembo lacquer", "ea0a0e", 0.276, 0.241, 0.59, 0.108)
        mat("brake", "Directional iron rotor", "a8a69f", 0.927, 0.223)
        mat("tire", "Sidewall rubber", "211f20", 0, 0.309)
        mat("tread", "Tread compound", "635d51", 0, 0.561)
        mat("tireletter", "Molded lettering", "333231", 0, 0.323)


mat("tailRed", "Deep red polycarbonate", "df0013", 0.14, 0.028, 0.95, 0.022, 0.311, 1.493, False)
mat(
    "tailColorless",
    "Clear reversing light window",
    "bcc7d1",
    0.094,
    0.025,
    0.94,
    0.022,
    0.131,
    1.493,
    False,
)
mat("tailLiner", "Tail lens rear surface", "9d948d", 0.08, 0.032, 0.14, 0.032, 0.011, 1.493, False)
mat("imprint", "Embossed resin mark", "d43934", 0.065, 0.154, 0.24, 0.076, 0.21, 1.49, False)
mat("prism", "Internal red prism", "9c000f", 0.64, 0.16, 0.544, 0.068)
mat("sleeve", "Stepped reflector barrel", "a61712", 0.97, 0.046, 0.11, 0.035)
mat("lipSilver", "Rolled reflector lip", "ee7260", 0.996, 0.033, 0.09, 0.033)
mat("stopCavity", "Polished stop light housing", "e3412e", 0.97, 0.059, 0.09, 0.058)
mat("reflectorCase", "Volcano red casing", "6f0108", 0.488, 0.188, 0.53, 0.077)
mat("sidePrism", "Corner reflector", "bd0714", 0.66, 0.127, 0.1, 0.066)
mat("rearPrism", "Prism shoulder", "8e0712", 0.53, 0.167, 0.39, 0.088)
mat("hotFoil", "Lamp retainer metal", "ef3f38", 0.794, 0.105, 0.27, 0.047)
mat("saddle", "Textured pivot cover", "161619", 0.075, 0.44, 0.16, 0.16)
