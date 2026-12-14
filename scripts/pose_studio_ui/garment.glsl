uniform bool dressed;
uniform sampler2D printAtlas;
uniform float avatarTiles;
uniform bvec4 bodyMask;

// Coordinates are millimetres in the unposed mesh, relative to its centre line.
vec3 surfaceTint(vec3 p, vec3 skinColor) {
    if (avatarTiles > 0.0) {
        float tile = floor(p.z + .5);
        vec2 origin = vec2(mod(tile, avatarTiles), floor(tile / avatarTiles));
        vec2 uv = (origin + .002 + .996 * fract(p.xy)) / avatarTiles;
        vec4 base = texture(printAtlas, uv);
        if (base.a < .5) discard;
        return base.rgb;
    }
    bool arm = abs(p.x) > (p.z < 1125.0 ? 350.0 : 160.0);
    int region = p.z > 1570.0 ? 0 : arm ? 2 : p.z < 1125.0 ? 3 : 1;
    if (!bodyMask[region]) discard;
    if (p.y > 9000.0) {
        float r = length(vec2(abs(p.x) - 29.0, p.z - 1703.0));
        return r < 2.7 ? vec3(.07) : r < 5.9 ? vec3(.29,.20,.14) : vec3(.87,.83,.79);
    }
    if (abs(p.x) > 300.0 || p.z > 1125.0 || p.z < 695.0) return skinColor;
    vec3 graphite = vec3(.18, .215, .275);
    vec3 crimson = vec3(.81, .08, .20);
    vec3 fabric = p.z > 1077.0 ? vec3(.095, .115, .16) : graphite;
    if (p.z < 714.0) fabric = vec3(.11, .14, .19);
    if (abs(p.z - 1077.0) < 2.0 || abs(p.z - 714.0) < 2.0) fabric = crimson;
    if (abs(p.x) > 145.0 && abs(p.y - 126.0) < 12.0 && p.z < 1077.0) fabric = crimson;
    if (p.y < 100.0) {
        vec2 uv = vec2(p.x / 300.0 + .5, (1125.0 - p.z) / 450.0);
        vec4 ink = texture(printAtlas, uv);
        fabric = mix(fabric, ink.rgb, ink.a);
    }
    return fabric;
}
