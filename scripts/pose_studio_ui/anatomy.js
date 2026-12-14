"use strict";

const AnatomyGeometry = (() => {
  const skinLayer = "Avatar skin";
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0]];
  const delta = (a, b) => a.map((x, i) => x - b[i]);
  function unit(vector) {
    const length = Math.hypot(...vector);
    return length > 1e-6 ? vector.map(value => value / length) : [0, 0, 0];
  }
  function floats(serialized) {
    return new Float32Array(Uint8Array.from(atob(serialized), char => char.charCodeAt(0)).buffer);
  }
  function decodeSkin(raw) {
    const {tracks} = raw;
    const faces = floats(raw.faces), local = raw.local ? floats(raw.local) : null, weight = floats(raw.weight), bone = floats(raw.bone);
    const size = weight.length / 4;
    const inverse = raw.inverseFrames ? floats(raw.inverseFrames) : null;
    const rest = raw.restPoints ? floats(raw.restPoints) : null;
    if (!size || !Number.isInteger(size) || (!inverse && local?.length !== size * 12) || bone.length !== size * 4 ||
        faces.length % 3 || !faces.every(i => Number.isInteger(i) && i >= 0 && i < size) ||
        !bone.every(i => Number.isInteger(i) && i >= 0 && i < tracks.length) ||
        (inverse && (inverse.length !== tracks.length * 16 || rest?.length !== size * 3))) {
      throw Error("Invalid avatar skin binding");
    }
    return {profile: raw.profile, atlas: raw.atlas, material: raw.material && floats(raw.material),
      regions: raw.regions && floats(raw.regions), allFaces: faces,
      tracks, faces, local, weight, bone, inverse, rest, positions: new Float32Array(size * 3),
      normals: new Float32Array(size * 3), vertices: new Float32Array(faces.length * 6)};
  }

  function dualQuaternion(matrix) {
    const a = matrix;
    const trace = a[0] + a[5] + a[10];
    let x, y, z, w;
    if (trace > 0) {
      const d = Math.sqrt(1 + trace) * 2;
      x = (a[6] - a[9]) / d; y = (a[8] - a[2]) / d; z = (a[1] - a[4]) / d; w = d / 4;
    } else if (a[0] > a[5] && a[0] > a[10]) {
      const d = Math.sqrt(1 + a[0] - a[5] - a[10]) * 2;
      x = d / 4; y = (a[1] + a[4]) / d; z = (a[2] + a[8]) / d; w = (a[6] - a[9]) / d;
    } else if (a[5] > a[10]) {
      const d = Math.sqrt(1 + a[5] - a[0] - a[10]) * 2;
      x = (a[1] + a[4]) / d; y = d / 4; z = (a[6] + a[9]) / d; w = (a[8] - a[2]) / d;
    } else {
      const d = Math.sqrt(1 + a[10] - a[0] - a[5]) * 2;
      x = (a[2] + a[8]) / d; y = (a[6] + a[9]) / d; z = d / 4; w = (a[1] - a[4]) / d;
    }
    [x, y, z, w] = unit([x, y, z, w]);
    const tx = a[12] / 2, ty = a[13] / 2, tz = a[14] / 2;
    return [x, y, z, w, w * tx + ty * z - tz * y, w * ty + tz * x - tx * z,
      w * tz + tx * y - ty * x, -tx * x - ty * y - tz * z];
  }

  function deformSkin(skin, matrices) {
    const {local, weight, bone, inverse, rest, positions} = skin;
    if (!inverse) {
      positions.fill(0);
      for (let i = 0; i < weight.length; i++) {
        const influence = weight[i];
        if (!influence) continue;
        const vertex = (i >> 2) * 3, offset = i * 3, matrix = matrices[bone[i]];
        for (let j = 0; j < 3; j++) {
          positions[vertex + j] += influence * (matrix[j] * local[offset] + matrix[4 + j] * local[offset + 1] +
            matrix[8 + j] * local[offset + 2] + matrix[12 + j]);
        }
      }
      return;
    }
    // Blend relative rigid transforms in dual-quaternion space to preserve
    // the soft-tissue volume across elbows, wrists, and finger bends.
    const joints = matrices.map((matrix, i) => dualQuaternion(
      ReplayScene.multiply(matrix, inverse.subarray(i * 16, i * 16 + 16))));
    for (let vertex = 0; vertex < positions.length / 3; vertex++) {
      const i = vertex * 4, k = vertex * 3, first = joints[bone[i]];
      let x = 0, y = 0, z = 0, w = 0, dx = 0, dy = 0, dz = 0, dw = 0;
      for (let j = i; j < i + 4; j++) {
        if (!weight[j]) continue;
        const q = joints[bone[j]];
        const sign = (first[0] * q[0] + first[1] * q[1] + first[2] * q[2] + first[3] * q[3]) < 0 ? -1 : 1;
        const gain = sign * weight[j];
        x += gain * q[0]; y += gain * q[1]; z += gain * q[2]; w += gain * q[3];
        dx += gain * q[4]; dy += gain * q[5]; dz += gain * q[6]; dw += gain * q[7];
      }
      const length = Math.hypot(x, y, z, w);
      x /= length; y /= length; z /= length; w /= length;
      dx /= length; dy /= length; dz /= length; dw /= length;
      const px = rest[k], py = rest[k + 1], pz = rest[k + 2];
      const cx = y * pz - z * py, cy = z * px - x * pz, cz = x * py - y * px;
      positions[k] = px + 2 * (w * cx + y * cz - z * cy + w * dx - dw * x - dy * z + dz * y);
      positions[k + 1] = py + 2 * (w * cy + z * cx - x * cz + w * dy - dw * y - dz * x + dx * z);
      positions[k + 2] = pz + 2 * (w * cz + x * cy - y * cx + w * dz - dw * z - dx * y + dy * x);
    }
  }

  function guardArmSkin(skin, poses, muscles) {
    if (!muscles?.length) return;
    const {tracks, weight, bone, positions} = skin;
    const rows = 19, sectors = 24;
    const deltaSkin = new Float32Array(positions.length);
    for (const side of ["r", "l"]) {
      const vector = name => poses.get("skin/" + name + "_" + side)?.slice(12, 15);
      const humerus = vector("humerus"), ulna = vector("ulna"), wrist = vector("lunate");
      if (!humerus || !ulna || !wrist) continue;
      for (const [start, end, names, limit] of [
        [humerus, ulna, ["humerus", "clavicle"], 70],
        [ulna, wrist, ["ulna", "radius", "lunate"], 59],
      ]) {
        const ids = names.map(name => tracks.indexOf("skin/" + name + "_" + side)).filter(id => id >= 0);
        const segment = delta(end, start);
        const length = Math.hypot(...segment);
        const axis = unit(segment);
        const xaxis = unit(cross(axis, Math.abs(axis[2]) < .8 ? [0, 0, 1] : [1, 0, 0]));
        const yaxis = cross(axis, xaxis);
        const grid = new Float32Array(rows * sectors);
        const dot = (x, y, z, v) => x * v[0] + y * v[1] + z * v[2];
        const row = v => Math.round((v / length + .08) / 1.16 * (rows - 1));
        const column = (x, y) => (Math.round(Math.atan2(y, x) * sectors / (2 * Math.PI)) + sectors) % sectors;
        for (let i = 0; i < muscles.length; i += 6) {
          const x = muscles[i] - start[0], y = muscles[i + 1] - start[1], z = muscles[i + 2] - start[2];
          const r = row(dot(x, y, z, axis));
          if (r < 0 || r >= rows) continue;
          const rx = dot(x, y, z, xaxis), ry = dot(x, y, z, yaxis), radius = Math.hypot(rx, ry);
          if (radius >= limit || radius < 10) continue;
          const at = r * sectors + column(rx, ry);
          grid[at] = Math.max(grid[at], radius + 2.8);
        }
        for (let i = 0; i < positions.length / 3; i++) {
          let share = 0;
          for (let j = 4 * i; j < 4 * i + 4; j++) if (ids.includes(bone[j])) share += weight[j];
          if (share < .16) continue;
          const at = 3 * i;
          const x = positions[at] - start[0], y = positions[at + 1] - start[1], z = positions[at + 2] - start[2];
          const r = row(dot(x, y, z, axis));
          if (r < 0 || r >= rows) continue;
          const rx = dot(x, y, z, xaxis), ry = dot(x, y, z, yaxis), radial = Math.hypot(rx, ry);
          if (radial < 8 || radial > limit) continue;
          const c = column(rx, ry);
          let clearance = 0;
          for (let dr = -1; dr <= 1; dr++) {
            if (r + dr < 0 || r + dr >= rows) continue;
            for (let dc = -2; dc <= 2; dc++) {
              const neighbor = grid[(r + dr) * sectors + (c + dc + sectors) % sectors];
              clearance = Math.max(clearance, (neighbor - radial) * (1 - .23 * Math.abs(dr) - .20 * Math.abs(dc)));
            }
          }
          const step = Math.min(clearance, 19) * Math.min(1, (share - .16) / .55) / radial;
          for (let j = 0; j < 3; j++) deltaSkin[at + j] += step * (rx * xaxis[j] + ry * yaxis[j]);
        }
      }
    }
    for (let i = 0; i < positions.length; i++) positions[i] += deltaSkin[i];
  }

  // Cache the affected vertices in material space. Only distances to the
  // moving muscle bellies are evaluated again for each pose (millimetres).
  function contourVertices(skin, name) {
    skin.contourVertices ??= new Map();
    if (skin.contourVertices.has(name)) return skin.contourVertices.get(name);
    const index = skin.tracks.indexOf("skin/" + name);
    const selected = [];
    for (let i = 0; i < skin.positions.length; i += 3) {
      let share = 0;
      if (name === "waist") {
        const z = skin.material[i + 2];
        if (Math.abs(skin.material[i]) < 190 && z > 975 && z < 1245)
          share = Math.min(1, (z - 975) / 70, (1245 - z) / 60);
      } else {
        for (let j = 4 * i / 3; j < 4 * i / 3 + 4; j++)
          if (skin.bone[j] === index) share += skin.weight[j];
      }
      if (share > 0) selected.push([i, share]);
    }
    skin.contourVertices.set(name, selected);
    return selected;
  }

  function shapeContours(skin, poses, contours) {
    const p = skin.positions;
    for (const [name, rings] of contours) {
      if (!rings.length) continue;
      const arm = name !== "waist";
      const start = arm && poses.get("skin/" + name).slice(12, 15);
      const axis = arm && delta(poses.get("skin/ulna_" + name.slice(-1)).slice(12, 15), start);
      const length2 = arm && axis.reduce((s, v) => s + v * v, 0);
      for (const [i, share] of contourVertices(skin, name)) {
        let dx = 0, dy = 0, dz = 0, taper = share;
        if (arm) {
          dx = p[i] - start[0]; dy = p[i+1] - start[1]; dz = p[i+2] - start[2];
          const t = (dx * axis[0] + dy * axis[1] + dz * axis[2]) / length2;
          if (!(t > .13 && t < .94)) continue;
          taper *= Math.sin(Math.PI * (t - .13) / .81) ** 2;
          dx -= t * axis[0]; dy -= t * axis[1]; dz -= t * axis[2];
        }
        // Use the outermost contribution, avoiding double counting where
        // multiple heads share one route. Taper smoothly toward both joints.
        let lift = 0;
        for (const [x, y, z, radius] of rings) {
          const a = p[i] - x, b = p[i+1] - y, c = p[i+2] - z;
          const d2 = a*a + b*b + c*c;
          if (arm) {
            const falloff = Math.max(0, 1 - d2 / (65 * 65));
            lift = Math.max(lift, .55 * radius * falloff ** 2);
          } else if (d2 < (radius + 5) ** 2) {
            const clearance = radius + 5 - Math.sqrt(d2);
            if (clearance > lift) { lift = clearance; dx = a; dy = b; dz = c; }
          }
        }
        if (!lift) continue;
        const scale = taper * lift / Math.max(1, Math.hypot(dx, dy, dz));
        p[i] += dx * scale; p[i+1] += dy * scale; p[i+2] += dz * scale;
      }
    }
  }

  function skinVertices(skin, poses, armMuscleVertices, contours) {
    const {tracks, faces, positions, normals, vertices} = skin;
    const matrices = tracks.map(name => poses.get(name));
    if (matrices.some(matrix => !matrix)) return null;
    normals.fill(0);
    deformSkin(skin, matrices);
    if (contours) shapeContours(skin, poses, contours);
    guardArmSkin(skin, poses, armMuscleVertices);
    for (let i = 0; i < faces.length; i += 3) {
      const a = faces[i] * 3, b = faces[i + 1] * 3, c = faces[i + 2] * 3;
      const bx = positions[b] - positions[a], by = positions[b + 1] - positions[a + 1];
      const bz = positions[b + 2] - positions[a + 2], cx = positions[c] - positions[a];
      const cy = positions[c + 1] - positions[a + 1], cz = positions[c + 2] - positions[a + 2];
      const nx = by * cz - bz * cy, ny = bz * cx - bx * cz, nz = bx * cy - by * cx;
      normals[a] += nx; normals[b] += nx; normals[c] += nx;
      normals[a + 1] += ny; normals[b + 1] += ny; normals[c + 1] += ny;
      normals[a + 2] += nz; normals[b + 2] += nz; normals[c + 2] += nz;
    }
    for (let i = 0; i < normals.length; i += 3) {
      const length = Math.hypot(normals[i], normals[i + 1], normals[i + 2]);
      if (length > 1e-6) {
        normals[i] /= length; normals[i + 1] /= length; normals[i + 2] /= length;
      } else {
        normals[i + 2] = 1;
      }
    }
    for (let i = 0; i < faces.length; i++) {
      const offset = faces[i] * 3, start = i * 6;
      for (let j = 0; j < 3; j++) {
        vertices[start + j] = positions[offset + j];
        vertices[start + 3 + j] = normals[offset + j];
      }
    }
    return vertices;
  }

  // Older arm replays contain a retired torso rig. Keep the original vertex
  // numbering so the sleeve continues to reference the same skin triangles.
  function replaySkin(raw, tracks, frameCount) {
    if (!raw?.sleeve) return raw;
    const skin = decodeSkin(raw);
    if (!skin.tracks.every(name => Object.hasOwn(tracks, name)) ||
        ![skin.weight, skin.inverse, skin.rest, skin.local].every(a => !a || a.every(Number.isFinite)))
      throw Error("Missing or invalid sleeve skin tracks.");
    const sleeve = decodeSleeve(raw.sleeve, skin.positions.length / 3, frameCount);
    if (!skin.tracks.some(name => ["skin/neck", "skin/head"].includes(name)) || skin.material) return raw;
    const arm = skin.tracks.map(name => name.endsWith("_r") && name !== "skin/clavicle_r");
    const faces = [];
    for (let i = 0; i < skin.faces.length; i += 3) {
      const triangle = skin.faces.subarray(i, i + 3);
      if (triangle.every(v => arm[skin.bone[4 * v]])) faces.push(...triangle);
    }
    const remaining = new Set(faces);
    if (!faces.length || !sleeve.indices.every(i => remaining.has(i)))
      throw Error("This sleeve needs its original arm surface.");
    const bytes = new Uint8Array(new Float32Array(faces).buffer);
    let binary = "";
    for (let i = 0; i < bytes.length; i += 8192) binary += String.fromCharCode(...bytes.subarray(i, i + 8192));
    return {...raw, faces:btoa(binary), alternate:null};
  }

  function decodeSleeve(raw, vertexCount, frameCount) {
    const indices = floats(raw.indices), weights = floats(raw.weights), contacts = floats(raw.contactIds);
    const rms = floats(raw.rms), valid = floats(raw.valid), n = raw.channels.length;
    const names = a => Array.isArray(a) && a.length && a.every(id => typeof id === "string" && id.trim())
      && new Set(a).size === a.length;
    if (!names(raw.channels) || !names(raw.electrodes) || raw.electrodes.length !== n ||
        !names(raw.regions) || raw.groups.length !== n ||
        !raw.groups.every(g => Number.isInteger(g) && g >= 0 && g < raw.regions.length) ||
        !Array.isArray(raw.scale) || raw.scale.length !== 2 || !raw.scale.every(Number.isFinite) ||
        raw.scale[0] < 0 || raw.scale[0] >= raw.scale[1] || typeof raw.binding !== "string" || !raw.binding.trim() ||
        (raw.cadMm && (!Array.isArray(raw.cadMm) || raw.cadMm.length !== n ||
          !raw.cadMm.every(p => Array.isArray(p) && p.length === 2 && p.every(Number.isFinite)))) ||
        !rms.every(v => Number.isFinite(v) && v >= 0) || !valid.every(v => v === 0 || v === 1) ||
        !contacts.length || contacts.length % 3 || new Set(contacts.filter(c => c >= 0)).size !== n ||
        indices.length !== contacts.length * 3 || weights.length !== indices.length ||
        !weights.every((w, i) => w >= -1e-5 && w <= 1.00001 &&
          (i % 3 || Math.abs(w + weights[i+1] + weights[i+2] - 1) < 1e-4)) ||
        rms.length !== n * frameCount || valid.length !== rms.length ||
        !indices.every(i => Number.isInteger(i) && i >= 0 && i < vertexCount) ||
        !contacts.every(i => Number.isInteger(i) && i >= -1 && i < n)) {
      throw Error("Invalid sleeve surface binding");
    }
    return {...raw, neighbors:null, indices, weights, contacts, rms, valid, vertices: new Float32Array(contacts.length * 9)};
  }

  const quiet = [.18, .57, .84], middle = [.37, .87, .77], high = [1, .55, .21];
  const stripColors = [[.44, .65, .94], [.54, .76, 1], [.38, .9, .76], [.98, .72, .40], [.98, .56, .46]];
  function amplitude(sleeve, contact, [lo, hi, mix]) {
    const count = sleeve.channels.length;
    const a = lo * count + contact, b = hi * count + contact;
    if (mix === 0 || lo === hi) return sleeve.valid[a] ? sleeve.rms[a] : null;
    if (mix === 1) return sleeve.valid[b] ? sleeve.rms[b] : null;
    if (!sleeve.valid[a] || !sleeve.valid[b]) return null;
    return sleeve.rms[a] + (sleeve.rms[b] - sleeve.rms[a]) * mix;
  }

  function electrodeColor(sleeve, contact, frame, mode) {
    if (contact < 0) return [.73, .70, .63];
    if (mode === "placement") return stripColors[sleeve.groups[contact] % stripColors.length];
    const energy = amplitude(sleeve, contact, frame);
    if (energy === null) return [.47, .46, .45];
    return magnitudeColor(sleeve, energy);
  }

  function magnitudeColor(sleeve, energy) {
    const level = Math.min(1, Math.max(0, (energy - sleeve.scale[0]) / (sleeve.scale[1] - sleeve.scale[0])));
    const low = level < .5 ? quiet : middle, upper = level < .5 ? middle : high;
    const mix = level < .5 ? level * 2 : level * 2 - 1;
    return low.map((value, i) => value + (upper[i] - value) * mix);
  }

  // Derive a local interpolation stencil on the original skin in millimetres.
  // Never interpolate between strips, or across a missing nearest electrode.
  function surfaceNeighbors(sleeve, skin) {
    const points = skin.rest || skin.positions;
    const {indices, weights, contacts, groups} = sleeve;
    function anchor(i) {
      const a = i*3;
      return [0,1,2].map(k => weights[a]*points[indices[a]*3+k] +
        weights[a+1]*points[indices[a+1]*3+k] + weights[a+2]*points[indices[a+2]*3+k]);
    }
    const centers = groups.map(() => [0,0,0]);
    const sizes = groups.map(() => 0);
    contacts.forEach((id,i) => {
      if (id < 0) return;
      const p = anchor(i);
      for (let k=0; k<3; k++) centers[id][k] += p[k];
      sizes[id]++;
    });
    centers.forEach((p,id) => p.forEach((v,k) => { p[k] = v/sizes[id]; }));
    return Array.from(contacts,(id,i) => {
      if (id >= 0) return null;
      const p = anchor(i);
      const neighbors = [];
      centers.forEach((q,j) => {
        const d2 = (p[0]-q[0])**2 + (p[1]-q[1])**2 + (p[2]-q[2])**2;
        if (d2 <= 18**2) neighbors.push({id:j,weight:1/Math.max(1,d2)});
      });
      neighbors.sort((a,b) => b.weight-a.weight);
      return neighbors.filter(n => groups[n.id] === groups[neighbors[0].id]).slice(0,3);
    });
  }

  function surfaceColor(sleeve, neighbors, frame) {
    let total = 0, sum = 0;
    for (const {id,weight} of neighbors) {
      const value = amplitude(sleeve,id,frame);
      if (value === null) return [.38,.38,.38];
      sum += weight*value;
      total += weight;
    }
    return total ? magnitudeColor(sleeve,sum/total) : [.38,.38,.38];
  }

  function sleeveVertices(sleeve, skin, frame, mode) {
    const {indices, weights, contacts, vertices} = sleeve;
    const position = skin.positions, normal = skin.normals;
    if (mode === "surface") sleeve.neighbors ??= surfaceNeighbors(sleeve,skin);
    const colors = Array.from({length: sleeve.channels.length + 1},
      (_, i) => electrodeColor(sleeve, i - 1, frame, mode));
    for (let i = 0; i < contacts.length; i++) {
      const padding = contacts[i] < 0 ? 0.9 : 1.95;
      const start = i * 9, anchor = i * 3;
      const color = mode === "surface" && contacts[i] < 0 ?
        surfaceColor(sleeve,sleeve.neighbors[i],frame) : colors[contacts[i]+1];
      for (let j = 0; j < 3; j++) {
        const a = indices[anchor] * 3 + j, b = indices[anchor + 1] * 3 + j, c = indices[anchor + 2] * 3 + j;
        const u = weights[anchor], v = weights[anchor + 1], w = weights[anchor + 2];
        const n = u * normal[a] + v * normal[b] + w * normal[c];
        vertices[start + j] = u * position[a] + v * position[b] + w * position[c] + padding * n;
        vertices[start + 3 + j] = n;
        vertices[start + 6 + j] = color[j];
      }
    }
    return vertices;
  }

  function pathPoints(path, frame, livePose) {
    if (livePose) return livePose.paths[path.id];
    const [lo, hi, t] = frame;
    const count = path.count * 3;
    return Array.from({length: count}, (_, i) => {
      const a = path.values[lo * count + i], b = path.values[hi * count + i];
      return a + t * (b - a);
    });
  }
  const sides = 10, bellyRings = 11, tendonRings = 5;
  const tubeVertices = (bellyRings - 1) * sides * 6;
  const tendonVertices = 2 * (tendonRings - 1) * sides * 6;
  const circle = Array.from({length: sides}, (_, i) =>
    [Math.cos(2 * Math.PI * i / sides), Math.sin(2 * Math.PI * i / sides)]);

  function appendTube(target, start, centers, profile, thickness) {
    const surface = [];
    let previous;
    const rings = centers.length;
    for (let i = 0; i < rings; i++) {
      const tangent = unit(delta(centers[Math.min(i + 1, rings - 1)], centers[Math.max(i - 1, 0)]));
      const reference = previous || (Math.abs(tangent[2]) < .88 ? [0, 0, 1] : [1, 0, 0]);
      let normal = unit(cross(tangent, reference));
      if (!normal.some(Boolean)) normal = unit(cross(tangent, [0, 1, .1]));
      const across = unit(cross(normal, tangent));
      previous = across;
      const width = profile(i / (rings - 1));
      surface.push(circle.map(([c, s]) => {
        const offset = normal.map((n, axis) => c * n + s * across[axis] * thickness);
        const outward = unit(normal.map((n, axis) => c * n + s * across[axis] / thickness));
        return [...centers[i].map((v, axis) => v + offset[axis] * width), ...outward];
      }));
    }
    for (let i = 0; i < rings - 1; i++) for (let j = 0; j < sides; j++) {
      const k = (j + 1) % sides;
      const a = surface[i][j], b = surface[i + 1][j], c = surface[i + 1][k], d = surface[i][k];
      for (const vertex of [a, b, c, a, c, d]) {
        target.set(vertex, start);
        start += 6;
      }
    }
    return start;
  }

  function appendMuscle(belly, tendons, used, path, points, contour) {
    if (!points) return;
    const point = t => {
      const at = t * (path.count - 1), lo = Math.floor(at), mix = at - lo;
      return [0, 1, 2].map(i => points[lo * 3 + i] * (1 - mix) +
        points[Math.min(path.count - 1, lo + 1) * 3 + i] * mix);
    };
    const centers = (a, b, n) => Array.from({length: n}, (_, i) => point(a + (b - a) * i / (n - 1)));
    const length = centers(0, 1, path.count).slice(1).reduce((sum, position, i) =>
      sum + Math.hypot(...delta(position, point(i / (path.count - 1)))), 0);
    if (length < 3) return;
    const [a, b, peak, radius, thickness] = path.profile ?? [.10, .75, .45, Math.min(9, length * .03), .78];
    // Preserve the appearance of volume as the route shortens or lengthens.
    const width = radius * Math.min(1.16, Math.max(.86, Math.sqrt((path.neutralLengthMm || length) / length)));
    const cord = Math.min(2.4, Math.max(.75, radius * .15));
    const rings = centers(a, b, bellyRings);
    const profile = t => {
      const phase = t < peak ? t / peak / 2 : .5 + (t - peak) / (1 - peak) / 2;
      return cord + (width - cord) * Math.sin(Math.PI * phase) ** .78;
    };
    if (contour) rings.forEach((center, i) => contour.push([...center, profile(i / (bellyRings - 1))]));
    if (!belly) return;
    used.belly = appendTube(belly, used.belly, rings, profile, thickness);
    used.tendons = appendTube(tendons, used.tendons, centers(.014, a + .01, tendonRings),
      t => cord * (.62 + .38 * t), .88);
    used.tendons = appendTube(tendons, used.tendons, centers(b - .01, .989, tendonRings),
      t => cord * (1 - .42 * t), .88);
  }

  return {skinLayer, decodeSkin, skinVertices, decodeSleeve, sleeveVertices, replaySkin, amplitude, electrodeColor,
    pathPoints, tubeVertices, tendonVertices, appendMuscle};
})();
