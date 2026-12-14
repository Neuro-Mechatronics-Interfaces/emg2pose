"use strict";

// Texture and vertex attributes are static until the visible regions change.
const StudioGarment = {
  create(gl, redraw) {
    const buffer = gl.createBuffer(), texture = gl.createTexture();
    const mask = gl.getUniformLocation(gl.getParameter(gl.CURRENT_PROGRAM), "bodyMask");
    const tiles = gl.getUniformLocation(gl.getParameter(gl.CURRENT_PROGRAM), "avatarTiles");
    const imported = gl.createTexture();
    let active = null;
    const canvas = document.createElement("canvas");
    canvas.width = 1200;
    canvas.height = 1800;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#ffffff";
    ctx.font = "bold 92px Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Neuromechatronics Lab", 600, 126, 990);
    function upload() {
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, canvas);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.generateMipmap(gl.TEXTURE_2D);
    }
    upload();
    const logo = new Image();
    logo.onload = () => {
      ctx.drawImage(logo, 780, 1120, 300, 300);
      upload();
      redraw();
    };
    logo.src = "/lab-logo.png";
    return {
      filter(skin, visible) {
        if (skin.atlas && active !== skin.atlas) {
          gl.bindTexture(gl.TEXTURE_2D, imported);
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, skin.atlas.canvas);
          gl.generateMipmap(gl.TEXTURE_2D);
        }
        active = skin.atlas;
        const faces = skin.allFaces;
        gl.uniform4iv(mask, visible.map(Number));
        // Keep boundary triangles for exact clipping in the fragment shader.
        const selected = new Float32Array(faces.length);
        let count = 0;
        for (let i = 0; i < faces.length; i += 3) {
          if (visible[skin.regions[faces[i]]] || visible[skin.regions[faces[i+1]]] ||
              visible[skin.regions[faces[i+2]]]) {
            selected[count++] = faces[i];
            selected[count++] = faces[i+1];
            selected[count++] = faces[i+2];
          }
        }
        skin.faces = selected.subarray(0, count);
        skin.vertices = new Float32Array(skin.faces.length * 6);
        const coords = new Float32Array(skin.faces.length * 3);
        for (let i = 0; i < skin.faces.length; i++) {
          const k = skin.faces[i] * 3;
          coords.set(skin.material.subarray(k, k + 3), i * 3);
        }
        gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
        gl.bufferData(gl.ARRAY_BUFFER, coords, gl.STATIC_DRAW);
      },
      bind(uniform) {
        gl.uniform1f(tiles, active?.tiles || 0);
        gl.bindTexture(gl.TEXTURE_2D, active ? imported : texture);
        gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
        gl.enableVertexAttribArray(2);
        gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 0, 0);
        gl.uniform1i(uniform, 1);
      },
      unbind(uniform) {
        gl.uniform1i(uniform, 0);
        gl.disableVertexAttribArray(2);
      },
    };
  },
};
