/*
 * Copyright 2026 Anont187
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/
 */

#version 430 core

layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;

const float multiBounceFeedbackMultiplier = 0.45;
// WARNING: unserious comments
// i guess ill put comments in compute because this is so hard to understand
// this buffer contains final gi output yes
layout(std430, binding = 0) buffer giOutputBuffer {
	uint giOutput[];
};

// the voxel material id uploaded by the cpu
// here: 0 = air, 1 = stone, 2 = dirt, 3 = grass, 4 = snow

layout(std430, binding = 3) readonly buffer voxelInputBuffer {
	uint voxelType[];
};

// 1 pass rcgi woo

layout(std430, binding = 4) buffer giHistoryBuffer {
	vec4 giHistory[];
};

// some uniforms

uniform int uCascadeIndex;
uniform vec3 uSunDir;
uniform int uFrameIndex;
uniform ivec3 giOrigins[3];
uniform float giVoxelSizes[3];
uniform int uGiDim;
uniform int uRayCount;
uniform int uFillPass;

int nGi;

uint voxelIndex(ivec3 p) {
	nGi = int(uGiDim);
	return uint((p.z * nGi + p.y) * nGi + p.x);
}

bool insideGrid(ivec3 p) {
	nGi = int(uGiDim);
	return all(greaterThanEqual(p, ivec3(0))) && all(lessThan(p, ivec3(nGi)));
}

vec3 albedoFor(uint type) {
	if (type == 1u) return vec3(0.15, 0.15, 0.17);
	if (type == 2u) return vec3(0.32, 0.24, 0.18);
	if (type == 3u) return vec3(0.07, 0.23, 0.03);
	if (type == 4u) return vec3(0.83, 0.87, 0.93);

	return vec3(0.0);
}

vec3 getRayDir(int r, float jitter) {
    float y = 1.0 - 2.0 * ((float(r) + 0.5) / float(uRayCount));

    float a = float(r) * 2.39996323 + jitter;

    float rad = sqrt(max(0.0, 1.0 - y * y));

    return vec3(cos(a) * rad, y, sin(a) * rad);
}

vec3 sampleUpperCascade(int upperC, vec3 wp) {
	uint giVoxels = uint(uGiDim * uGiDim * uGiDim);

	vec3 p = (wp - vec3(giOrigins[upperC])) / giVoxelSizes[upperC] - vec3(0.5);

	p = clamp(p, vec3(0.0), vec3(float(uGiDim - 1)));

	ivec3 b = ivec3(floor(p));
    ivec3 h = min(b + ivec3(1), ivec3(uGiDim - 1));

    vec3 f = fract(p);

    uint base = uint(upperC) * giVoxels;

    vec3 v000 = unpackUnorm4x8(giOutput[base + voxelIndex(ivec3(b.x, b.y, b.z))]).rgb;
    vec3 v100 = unpackUnorm4x8(giOutput[base + voxelIndex(ivec3(h.x, b.y, b.z))]).rgb;
    vec3 v010 = unpackUnorm4x8(giOutput[base + voxelIndex(ivec3(b.x, h.y, b.z))]).rgb;
    vec3 v110 = unpackUnorm4x8(giOutput[base + voxelIndex(ivec3(h.x, h.y, b.z))]).rgb;
    vec3 v001 = unpackUnorm4x8(giOutput[base + voxelIndex(ivec3(b.x, b.y, h.z))]).rgb;
    vec3 v101 = unpackUnorm4x8(giOutput[base + voxelIndex(ivec3(h.x, b.y, h.z))]).rgb;
    vec3 v011 = unpackUnorm4x8(giOutput[base + voxelIndex(ivec3(b.x, h.y, h.z))]).rgb;
    vec3 v111 = unpackUnorm4x8(giOutput[base + voxelIndex(ivec3(h.x, h.y, h.z))]).rgb;
    vec3 x00 = mix(v000, v100, f.x);
    vec3 x10 = mix(v010, v110, f.x);
    vec3 x01 = mix(v001, v101, f.x);
    vec3 x11 = mix(v011, v111, f.x);

    return mix(mix(x00, x10, f.y), mix(x01, x11, f.y), f.z);
}

void main() {
	uint giVoxels = uint(uGiDim * uGiDim * uGiDim);

	nGi = int(uGiDim);

	ivec3 p = ivec3(gl_GlobalInvocationID.xyz);
	if (!insideGrid(p)) return;

	// no more stages, 1 pass

	uint localIdx = voxelIndex(p);
	uint cOffset = uint(uCascadeIndex) * giVoxels;
	uint gIdx = cOffset + localIdx;
	if (uFillPass == 1) {
		if (voxelType[gIdx] == 0u) return;

		vec3 sum = vec3(0.0);

		float wsum = 0.0;

		ivec3 dirs[6] = ivec3[6](ivec3(1, 0, 0), ivec3(-1, 0, 0), ivec3(0, 1, 0), ivec3(0, -1, 0), ivec3(0, 0, 1), ivec3(0, 0, -1));

		for (int d = 0; d < 6; d++) {
			ivec3 np = p + dirs[d];
			if (!insideGrid(np)) continue;

			uint ni = cOffset + voxelIndex(np);
			if (voxelType[ni] == 0u) {
				sum += unpackUnorm4x8(giOutput[ni]).rgb;
				wsum += 1.0;
			}
		}

		vec3 avg = (wsum > 0.0) ? sum / wsum : vec3(0.0);

		giHistory[gIdx] = vec4(avg, 1.0);
    	giOutput[gIdx] = packUnorm4x8(vec4(clamp(avg, 0.0, 1.0), 1.0));
    	
    	return;
	}

	// bool hasNearbySolid = false;

	// for (int z = -1; z <= 1 && !hasNearbySolid; z++) {
	// 	for (int y = -1; y <= 1 && !hasNearbySolid; y++) {
	// 		for (int x = -1; x <= 1; x++) {
	// 			ivec3 np = p + ivec3(x, y, z);
	// 			if (insideGrid(np) && voxelType[cOffset + voxelIndex(np)] != 0u) {
	// 				hasNearbySolid = true;
	// 				break;
	// 			}
	// 		}
	// 	}
	// }

	// if (!hasNearbySolid) {
	// 	giHistory[gIdx] = vec4(0.0);
	// 	giOutput[gIdx] = 0u;

	// 	return;
	// }

	float tStart = (uCascadeIndex == 0) ? 0.6 : (uCascadeIndex == 1) ? 4.0 : 10.0;
	float tEnd = (uCascadeIndex == 0) ? 4.0 : (uCascadeIndex == 1) ? 10.0 : 20.0;
	float dt = (tEnd - tStart) * 0.25;
	float jitter = fract(float(uFrameIndex) * 0.6180339 + float(localIdx) * 0.073) * 6.2831853;

	vec3 probeLocal = vec3(p) + 0.5;
	vec3 probeWorld = vec3(giOrigins[uCascadeIndex]) + probeLocal * giVoxelSizes[uCascadeIndex];

	float sunH = uSunDir.y;
	float day = clamp(sunH * 3.0, 0.0, 1.0);
	float golden = clamp(1.0 - abs(sunH - 0.10) / 0.18, 0.0, 1.0);
	float blue = clamp(1.0 - abs(sunH + 0.06) / 0.14, 0.0, 1.0);

	vec3 sunCol = mix(vec3(0.12, 0.18, 0.32), vec3(1.00, 0.96, 0.90), day);
	sunCol = mix(sunCol, vec3(1.00, 0.52, 0.20), golden);

	vec3 skyCol = mix(vec3(0.02, 0.04, 0.09), vec3(0.36, 0.64, 1.00), day);
	skyCol = mix(skyCol, vec3(0.12, 0.24, 0.52), blue);

    vec3 rad = vec3(0.0);

    for (int r = 0; r < uRayCount; ++r) {
    	vec3 rd = getRayDir(r, jitter);

    	bool hit = false;

    	uint hitType = 0u;

    	ivec3 hitVox = p;

    	for (int s = 0; s < 4; ++s) {
    		ivec3 q = ivec3(floor(probeLocal + rd * (tStart + (float(s) + 0.5) * dt)));
    		if (!insideGrid(q)) break;

    		uint vt = voxelType[cOffset + voxelIndex(q)];
    		if (vt != 0u) {
    			hit = true;
    			hitType = vt;
    			hitVox = q;

    			break;
    		}
    	}

    	if (hit) {
    		vec3 albedo = albedoFor(hitType) * 1.8;

    		ivec3 airVox = hitVox - ivec3(round(rd));
    		ivec3 sampleVox = insideGrid(airVox) ? airVox : hitVox;

    		bool sh = insideGrid(hitVox + ivec3(round(uSunDir * 3.0))) && voxelType[cOffset + voxelIndex(hitVox + ivec3(round(uSunDir * 3.0)))] != 0u;

    		vec3 direct = albedo * sunCol * day * (sh ? 0.10 : 1.0);
    		vec3 bounce = albedo * giHistory[cOffset + voxelIndex(sampleVox)].rgb * multiBounceFeedbackMultiplier;

    		rad += direct + bounce;
    	} else if (uCascadeIndex < 2) {
    		rad += sampleUpperCascade(uCascadeIndex + 1, probeWorld + rd * (tEnd * giVoxelSizes[uCascadeIndex]));
    	} else {
    		rad += skyCol * (rd.y * 0.4 + 0.6);
    	}
    }

    vec3 blended = mix(giHistory[gIdx].rgb, rad / float(uRayCount), 0.20);

    giHistory[gIdx] = vec4(blended, 1.0);

    giOutput[gIdx] = packUnorm4x8(vec4(clamp(blended, 0.0, 1.0), 1.0));
}