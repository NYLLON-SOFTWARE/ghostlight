#include <metal_stdlib>
using namespace metal;

constant bool kHasSkinning [[function_constant(0)]];

// MARK: - Canonical Buffer Layouts (byte-for-byte identical to Swift)

struct StageVertex {
    float4 position;   // xyz, 1.0
    float4 normal;     // xyz, 0.0
    float4 tangent;    // xyz, handedness
    float4 uvAndPad;   // u, v, 0, 0
    float4 color;      // linear RGBA
};

struct SkinVertex {
    ushort4 jointIndices;
    float4 jointWeights;
};

struct FrameUniforms {
    float4x4 viewProjection;
    float4x4 lightViewProjection;
    float4 eyeStagePos;          // xyz = eye position in stage meters, w = time (sec)
    float4 lightDirAndIntensity; // xyz = normalized dir toward key light, w = shadow strength
    float4 accentAndLook;        // rgb = accentColor, w = 0 (solid) | 1 (hologram)
    float4 glowCenterAndParams;  // xy = glowCenterStageXZ, z = glowRadiusMeters, w = isFloorPanel (0/1)
    float4 stageDims;            // x = width, y = wallHeight, z = floorDepth, w = curvedBandWidth
    float4 roomParams;           // x = isDeepRoom (0/1), y = clipReflectionAtCrease (0/1), zw = reserved
};

struct ObjectUniforms {
    float4x4 modelMatrix;
    float4x4 normalMatrix;
    float4 baseColor;
    float4 emissiveAndOpacity;     // rgb = emissive, w = opacity
    float4 pbrParams;              // x = metallic, y = roughness, z = reflectionOpacity (0 = normal), w = alphaCutoff
    float4 hologramTintAndFlags;   // rgb = custom hologram tint, w = hasCustomTint (0/1)
    uint4 materialFlags;           // x = bitmask
    float4 holoTransmissionParams; // x = baseFadeMinY, y = baseFadeMaxY, z = coreOpacity, w = rimBoost
    float4 holoTransmissionExtra;  // x = glitchIntensity, y = isEyeOrMouthInterior (0/1), zw = reserved
};

// 16-byte sparse FP16 morph delta matching Swift `MorphDeltaGPU` byte-for-byte.
struct MorphDeltaGPU {
    ushort shapeIndex;
    ushort pad;
    half dPosX;
    half dPosY;
    half dPosZ;
    half dNormX;
    half dNormY;
    half dNormZ;
};

struct DeformParams {
    uint vertexCount;
    uint jointCount;
    uint hasMorphs;
    uint hasSkinning;
};

// materialFlags.x bit definitions
constant uint kFlagUsesVertexColor = (1u << 0);
constant uint kFlagUnlit           = (1u << 1);
constant uint kFlagHasAlbedoTex    = (1u << 2);
constant uint kFlagHasNormalTex    = (1u << 3);
constant uint kFlagHasRoughnessTex = (1u << 4);
constant uint kFlagHasMetallicTex  = (1u << 5);
constant uint kFlagHasEmissiveTex  = (1u << 6);
constant uint kFlagStageGridFloor  = (1u << 7);
constant uint kFlagStageGridWall   = (1u << 8);
constant uint kFlagClipBelowFadeMinY = (1u << 9);
constant uint kFlagAlphaMask       = (1u << 10);

struct ShadowMaskVertexOut {
    float4 clipPos [[position]];
    float2 uv;
    float4 color;
};

struct StageVertexOut {
    float4 clipPos [[position]];
    float3 worldPos;
    float3 worldNormal;
    float4 worldTangent;
    float2 uv;
    float4 color;
    float4 shadowCoord;
};

struct MoteVertexOut {
    float4 clipPos [[position]];
    float pointSize [[point_size]];
    float4 color;
    float twinkle;
};

// MARK: - Pass 0 GPU Compute Kernel: Sparse FP16 Morph Targets + Dual-Quaternion Skinning (DQS)

inline float4 mat3ToUnitQuat(float3x3 m) {
    // Columns of m are m[0], m[1], m[2]; entry (row r, col c) is m[c][r].
    float m00 = m[0][0], m11 = m[1][1], m22 = m[2][2];
    float trace = m00 + m11 + m22;
    float4 q;
    if (trace > 0.0) {
        float s = sqrt(trace + 1.0) * 2.0;
        q.w = 0.25 * s;
        q.x = (m[1][2] - m[2][1]) / s;
        q.y = (m[2][0] - m[0][2]) / s;
        q.z = (m[0][1] - m[1][0]) / s;
    } else if (m00 > m11 && m00 > m22) {
        float s = sqrt(max(1.0 + m00 - m11 - m22, 1e-8)) * 2.0;
        q.w = (m[1][2] - m[2][1]) / s;
        q.x = 0.25 * s;
        q.y = (m[0][1] + m[1][0]) / s;
        q.z = (m[2][0] + m[0][2]) / s;
    } else if (m11 > m22) {
        float s = sqrt(max(1.0 + m11 - m00 - m22, 1e-8)) * 2.0;
        q.w = (m[2][0] - m[0][2]) / s;
        q.x = (m[0][1] + m[1][0]) / s;
        q.y = 0.25 * s;
        q.z = (m[1][2] + m[2][1]) / s;
    } else {
        float s = sqrt(max(1.0 + m22 - m00 - m11, 1e-8)) * 2.0;
        q.w = (m[0][1] - m[1][0]) / s;
        q.x = (m[2][0] + m[0][2]) / s;
        q.y = (m[1][2] + m[2][1]) / s;
        q.z = 0.25 * s;
    }
    float len = length(q);
    return (len > 1e-6) ? (q / len) : float4(0.0, 0.0, 0.0, 1.0);
}

inline float3 quatRotateVec(float4 q, float3 v) {
    float3 uv = cross(q.xyz, v);
    float3 uuv = cross(q.xyz, uv);
    return v + 2.0 * (q.w * uv + uuv);
}

inline void matrixToDualQuat(
    float4x4 m,
    thread float4 &qr,
    thread float4 &qd,
    thread float &uniformScale,
    thread bool &isUniformRigid
) {
    float3 c0 = m[0].xyz;
    float3 c1 = m[1].xyz;
    float3 c2 = m[2].xyz;
    float lx = length(c0);
    float ly = length(c1);
    float lz = length(c2);

    float avgS = (lx + ly + lz) * (1.0 / 3.0);
    uniformScale = (avgS > 1e-6) ? avgS : 1.0;

    float3 r0 = (lx > 1e-6) ? (c0 / lx) : float3(1.0, 0.0, 0.0);
    float3 r1 = (ly > 1e-6) ? (c1 / ly) : float3(0.0, 1.0, 0.0);
    float3 r2 = (lz > 1e-6) ? (c2 / lz) : float3(0.0, 0.0, 1.0);

    float det = dot(r0, cross(r1, r2));
    float maxScaleDev = max(abs(lx - ly), max(abs(ly - lz), abs(lz - lx)));
    isUniformRigid = (det > 0.5) && (maxScaleDev <= 0.03 * max(uniformScale, 1e-4));

    // Gram-Schmidt orthonormalize rotation basis
    r1 = r1 - r0 * dot(r1, r0);
    float r1Len = length(r1);
    r1 = (r1Len > 1e-6) ? (r1 / r1Len) : float3(0.0, 1.0, 0.0);
    r2 = cross(r0, r1);

    qr = mat3ToUnitQuat(float3x3(r0, r1, r2));
    float3 t = m[3].xyz;
    qd = 0.5 * float4(
         t.x * qr.w + t.y * qr.z - t.z * qr.y,
        -t.x * qr.z + t.y * qr.w + t.z * qr.x,
         t.x * qr.y - t.y * qr.x + t.z * qr.w,
        -t.x * qr.x - t.y * qr.y - t.z * qr.z
    );
}

kernel void deformAvatarMeshKernel(
    uint vid [[thread_position_in_grid]],
    device const StageVertex *baseVertices [[buffer(0)]],
    device StageVertex *deformedVertices [[buffer(1)]],
    device const SkinVertex *skinVertices [[buffer(2)]],
    device const uint *morphOffsets [[buffer(3)]],
    device const MorphDeltaGPU *morphDeltas [[buffer(4)]],
    constant float *blendshapeWeights [[buffer(5)]],
    device const float4x4 *jointMatrices [[buffer(6)]],
    constant DeformParams &params [[buffer(7)]]
) {
    if (vid >= params.vertexCount) {
        return;
    }

    StageVertex v = baseVertices[vid];
    float3 pos = v.position.xyz;
    float3 norm = v.normal.xyz;
    float3 tang = v.tangent.xyz;
    float tangentHandedness = v.tangent.w;

    // 1. Sparse CSR FP16 Blendshape Morph Accumulation
    if (params.hasMorphs != 0u) {
        uint start = morphOffsets[vid];
        uint end = morphOffsets[vid + 1u];
        float3 dPosSum = float3(0.0);
        float3 dNormSum = float3(0.0);
        for (uint i = start; i < end; ++i) {
            MorphDeltaGPU d = morphDeltas[i];
            uint shapeIdx = uint(d.shapeIndex);
            if (shapeIdx < 52u) {
                float w = blendshapeWeights[shapeIdx];
                if (abs(w) >= 1e-4) {
                    dPosSum += float3(float(d.dPosX), float(d.dPosY), float(d.dPosZ)) * w;
                    dNormSum += float3(float(d.dNormX), float(d.dNormY), float(d.dNormZ)) * w;
                }
            }
        }
        pos += dPosSum;
        norm += dNormSum;
        float nLen = length(norm);
        norm = (nLen > 1e-6) ? (norm / nLen) : float3(0.0, 1.0, 0.0);
    }

    // 2. Dual-Quaternion Skinning (DQS) with automatic LBS fallback for non-uniform/mirrored matrices
    if (params.hasSkinning != 0u && params.jointCount > 0u) {
        SkinVertex sv = skinVertices[vid];
        uint maxJ = params.jointCount - 1u;
        uint jIdx[4] = {
            min(uint(sv.jointIndices.x), maxJ),
            min(uint(sv.jointIndices.y), maxJ),
            min(uint(sv.jointIndices.z), maxJ),
            min(uint(sv.jointIndices.w), maxJ)
        };
        float jW[4] = {
            max(sv.jointWeights.x, 0.0),
            max(sv.jointWeights.y, 0.0),
            max(sv.jointWeights.z, 0.0),
            max(sv.jointWeights.w, 0.0)
        };

        float wSum = jW[0] + jW[1] + jW[2] + jW[3];
        if (wSum > 1e-5) {
            float invSum = 1.0 / wSum;
            jW[0] *= invSum;
            jW[1] *= invSum;
            jW[2] *= invSum;
            jW[3] *= invSum;

            float4 dqReal = float4(0.0);
            float4 dqDual = float4(0.0);
            float4 refQuat = float4(0.0);
            bool hasRef = false;
            float blendScale = 0.0;
            bool canUseDQS = true;

            for (int k = 0; k < 4; ++k) {
                float w = jW[k];
                if (w < 1e-5) { continue; }
                float4 qr, qd;
                float uScale;
                bool isRigid;
                matrixToDualQuat(jointMatrices[jIdx[k]], qr, qd, uScale, isRigid);
                if (!isRigid) {
                    canUseDQS = false;
                    break;
                }
                if (!hasRef) {
                    refQuat = qr;
                    hasRef = true;
                } else if (dot(qr, refQuat) < 0.0) {
                    w = -w;
                }
                dqReal += qr * w;
                dqDual += qd * w;
                blendScale += abs(w) * uScale;
            }

            if (canUseDQS) {
                float dqNorm = length(dqReal);
                if (dqNorm > 1e-6) {
                    float invNorm = 1.0 / dqNorm;
                    dqReal *= invNorm;
                    dqDual *= invNorm;
                    // Enforce unit dual-quaternion orthogonality
                    dqDual -= dqReal * dot(dqReal, dqDual);

                    float3 tBlend = 2.0 * (
                        dqReal.w * dqDual.xyz -
                        dqDual.w * dqReal.xyz +
                        cross(dqReal.xyz, dqDual.xyz)
                    );
                    pos = quatRotateVec(dqReal, pos * blendScale) + tBlend;
                    norm = quatRotateVec(dqReal, norm);
                    tang = quatRotateVec(dqReal, tang);
                }
            } else {
                float4x4 lbsMat =
                    jointMatrices[jIdx[0]] * jW[0] +
                    jointMatrices[jIdx[1]] * jW[1] +
                    jointMatrices[jIdx[2]] * jW[2] +
                    jointMatrices[jIdx[3]] * jW[3];
                pos = (lbsMat * float4(pos, 1.0)).xyz;
                float3 c0 = lbsMat[0].xyz;
                float3 c1 = lbsMat[1].xyz;
                float3 c2 = lbsMat[2].xyz;
                float det3 = dot(c0, cross(c1, c2));
                // Cofactor matrix (adjugate transpose) is exact inverse-transpose up to positive scale,
                // preserving surface normals cleanly under non-uniform scaling & mirrored joints.
                float3x3 cofMat = float3x3(
                    cross(c1, c2),
                    cross(c2, c0),
                    cross(c0, c1)
                );
                norm = cofMat * norm;
                if (det3 < 0.0) {
                    norm = -norm;
                    tangentHandedness = -tangentHandedness;
                }
                float3x3 rot3 = float3x3(c0, c1, c2);
                tang = rot3 * tang;
            }
        }
    }

    // 3. Re-normalize normal and orthonormalize tangent
    float finalNLen = length(norm);
    norm = (finalNLen > 1e-6) ? (norm / finalNLen) : float3(0.0, 1.0, 0.0);

    float3 orthoT = tang - norm * dot(tang, norm);
    float finalTLen = length(orthoT);
    if (finalTLen > 1e-6) {
        tang = orthoT / finalTLen;
    } else {
        float3 fallbackUp = abs(norm.y) < 0.99 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
        tang = normalize(cross(fallbackUp, norm));
    }

    StageVertex outV = v;
    outV.position = float4(pos, 1.0);
    outV.normal = float4(norm, 0.0);
    outV.tangent = float4(tang, tangentHandedness);
    deformedVertices[vid] = outV;
}

// MARK: - Skinning Helper (Vertex Fallback Path)

inline void applySkinningIfNeeded(
    uint vertexID,
    thread float4 &localPos,
    thread float3 &localNormal,
    thread float3 &localTangent,
    device const SkinVertex *skinVertices,
    device const float4x4 *jointMatrices
) {
    if (kHasSkinning) {
        SkinVertex sv = skinVertices[vertexID];
        float4x4 skinMat =
            jointMatrices[sv.jointIndices.x] * sv.jointWeights.x +
            jointMatrices[sv.jointIndices.y] * sv.jointWeights.y +
            jointMatrices[sv.jointIndices.z] * sv.jointWeights.z +
            jointMatrices[sv.jointIndices.w] * sv.jointWeights.w;

        localPos = skinMat * localPos;
        float3x3 skinRot = float3x3(skinMat[0].xyz, skinMat[1].xyz, skinMat[2].xyz);
        localNormal = normalize(skinRot * localNormal);
        localTangent = normalize(skinRot * localTangent);
    }
}

// MARK: - Shadow Map Sampling (8-Tap Vogel-Disc PCF)

inline float interleavedGradientNoise(float2 pixelCoord) {
    float3 magic = float3(0.06711056, 0.00583715, 52.9829189);
    return fract(magic.z * fract(dot(pixelCoord, magic.xy)));
}

inline float sampleShadowPCF(
    float4 shadowCoord,
    float3 worldNormal,
    float3 lightDir,
    float2 screenXY,
    depth2d<float> shadowMap,
    sampler shadowSampler
) {
    float3 ndc = shadowCoord.xyz / max(shadowCoord.w, 1e-5);
    float2 uv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);

    if (uv.x <= 0.002 || uv.x >= 0.998 || uv.y <= 0.002 || uv.y >= 0.998 || ndc.z <= 0.0 || ndc.z >= 1.0) {
        return 1.0;
    }

    float nDotL = saturate(dot(worldNormal, lightDir));
    float bias = max(0.0014 * (1.0 - nDotL), 0.0006);
    float refDepth = ndc.z - bias;

    float2 texelSize = float2(1.0 / float(shadowMap.get_width()), 1.0 / float(shadowMap.get_height()));
    float filterRadius = 2.4;
    float baseAngle = interleavedGradientNoise(screenXY) * 6.2831853;

    float lit = 0.0;
    constexpr int kSamples = 8;
    constexpr float kGoldenAngle = 2.39996323;

    for (int i = 0; i < kSamples; ++i) {
        float r = sqrt((float(i) + 0.5) / float(kSamples)) * filterRadius;
        float theta = float(i) * kGoldenAngle + baseAngle;
        float2 offset = float2(cos(theta), sin(theta)) * r * texelSize;
        lit += shadowMap.sample_compare(shadowSampler, uv + offset, refDepth);
    }

    return lit / float(kSamples);
}

// MARK: - Studio Softbox Environment Reflection

inline float3 evaluateStudioEnvironment(float3 R, float roughness) {
    float3 dir = normalize(R);
    // Overhead warm-white softbox + cool side fill + obsidian floor below horizon
    float skyBlend = smoothstep(-0.15, 0.75, dir.y);
    float3 baseEnv = mix(float3(0.015, 0.02, 0.03), float3(0.14, 0.17, 0.22), skyBlend);

    // Primary rectangular overhead studio softbox
    float softboxY = smoothstep(0.45 - roughness * 0.35, 0.88, dir.y);
    float softboxX = 1.0 - smoothstep(0.35, 0.85 + roughness * 0.3, abs(dir.x));
    float softboxZ = 1.0 - smoothstep(0.25, 0.85 + roughness * 0.3, abs(dir.z - 0.15));
    float softbox = softboxY * softboxX * softboxZ;

    // Subtle cool cyan studio rim strip on back-left
    float rimStrip = pow(saturate(dot(dir, normalize(float3(-0.68, 0.42, -0.58)))), mix(18.0, 3.0, roughness));

    float3 env = baseEnv;
    env += float3(1.15, 1.18, 1.24) * softbox * mix(1.0, 0.35, roughness);
    env += float3(0.32, 0.62, 0.92) * rimStrip * mix(0.65, 0.22, roughness);
    return env;
}

// MARK: - GGX PBR Helpers

inline float distributionGGX(float NdotH, float roughness) {
    float a = max(roughness * roughness, 0.002);
    float a2 = a * a;
    float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    return a2 / (3.14159265 * denom * denom + 1e-6);
}

inline float geometrySchlickGGX(float NdotV, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) * 0.125;
    return NdotV / (NdotV * (1.0 - k) + k + 1e-6);
}

inline float geometrySmith(float NdotV, float NdotL, float roughness) {
    return geometrySchlickGGX(NdotV, roughness) * geometrySchlickGGX(NdotL, roughness);
}

inline float3 fresnelSchlick(float cosTheta, float3 F0) {
    return F0 + (1.0 - F0) * pow(saturate(1.0 - cosTheta), 5.0);
}

// MARK: - Vertex Shaders

vertex float4 shadowVertex(
    uint vertexID [[vertex_id]],
    device const StageVertex *vertices [[buffer(0)]],
    device const SkinVertex *skinVertices [[buffer(1)]],
    constant FrameUniforms &frame [[buffer(2)]],
    constant ObjectUniforms &object [[buffer(3)]],
    device const float4x4 *jointMatrices [[buffer(4)]]
) {
    StageVertex v = vertices[vertexID];
    float4 localPos = float4(v.position.xyz, 1.0);
    float3 localNormal = v.normal.xyz;
    float3 localTangent = v.tangent.xyz;

    applySkinningIfNeeded(vertexID, localPos, localNormal, localTangent, skinVertices, jointMatrices);

    float4 worldPos = object.modelMatrix * localPos;
    return frame.lightViewProjection * worldPos;
}

vertex ShadowMaskVertexOut shadowMaskVertex(
    uint vertexID [[vertex_id]],
    device const StageVertex *vertices [[buffer(0)]],
    device const SkinVertex *skinVertices [[buffer(1)]],
    constant FrameUniforms &frame [[buffer(2)]],
    constant ObjectUniforms &object [[buffer(3)]],
    device const float4x4 *jointMatrices [[buffer(4)]]
) {
    StageVertex v = vertices[vertexID];
    float4 localPos = float4(v.position.xyz, 1.0);
    float3 localNormal = v.normal.xyz;
    float3 localTangent = v.tangent.xyz;

    applySkinningIfNeeded(vertexID, localPos, localNormal, localTangent, skinVertices, jointMatrices);

    float4 worldPos = object.modelMatrix * localPos;
    ShadowMaskVertexOut out;
    out.clipPos = frame.lightViewProjection * worldPos;
    out.uv = v.uvAndPad.xy;
    out.color = v.color;
    return out;
}

fragment void shadowMaskFragment(
    ShadowMaskVertexOut in [[stage_in]],
    constant ObjectUniforms &object [[buffer(3)]],
    texture2d<float> albedoTex [[texture(0)]],
    sampler linearSampler [[sampler(0)]]
) {
    uint flags = object.materialFlags.x;
    float alpha = object.baseColor.a * object.emissiveAndOpacity.w;
    if ((flags & kFlagUsesVertexColor) != 0u) {
        alpha *= in.color.a;
    }
    if ((flags & kFlagHasAlbedoTex) != 0u) {
        alpha *= albedoTex.sample(linearSampler, in.uv).a;
    }
    if (alpha < object.pbrParams.w) {
        discard_fragment();
    }
}

vertex StageVertexOut stageVertex(
    uint vertexID [[vertex_id]],
    device const StageVertex *vertices [[buffer(0)]],
    device const SkinVertex *skinVertices [[buffer(1)]],
    constant FrameUniforms &frame [[buffer(2)]],
    constant ObjectUniforms &object [[buffer(3)]],
    device const float4x4 *jointMatrices [[buffer(4)]]
) {
    StageVertex v = vertices[vertexID];
    float4 localPos = float4(v.position.xyz, 1.0);
    float3 localNormal = v.normal.xyz;
    float3 localTangent = v.tangent.xyz;

    applySkinningIfNeeded(vertexID, localPos, localNormal, localTangent, skinVertices, jointMatrices);

    float4 worldPos = object.modelMatrix * localPos;
    float3x3 nMat = float3x3(object.normalMatrix[0].xyz, object.normalMatrix[1].xyz, object.normalMatrix[2].xyz);
    float3 wNormal = normalize(nMat * localNormal);
    float3 wTangent = normalize(nMat * localTangent);

    StageVertexOut out;
    out.clipPos = frame.viewProjection * worldPos;
    out.worldPos = worldPos.xyz;
    out.worldNormal = wNormal;
    out.worldTangent = float4(wTangent, v.tangent.w);
    out.uv = v.uvAndPad.xy;
    out.color = v.color;
    out.shadowCoord = frame.lightViewProjection * worldPos;
    return out;
}

// MARK: - Dotted Stage Grid Fragment Shader (Floor & Wall with Shadows + Pulse Glow)

fragment float4 stageGridFragment(
    StageVertexOut in [[stage_in]],
    constant FrameUniforms &frame [[buffer(2)]],
    constant ObjectUniforms &object [[buffer(3)]],
    depth2d<float> shadowMap [[texture(5)]],
    sampler shadowSampler [[sampler(2)]]
) {
    // in.uv holds physical panel coordinates in meters:
    //   Coplanar/Vertical90: u ∈ [-width/2, +width/2], v ∈ [0, floorDepth] (floor) or [0, wallHeight] (wall)
    //   Deep Room:           u = worldPos.x, v = worldPos.z ∈ [-0.24, floorDepth] seamlessly across z = 0
    bool isFloor = (object.materialFlags.x & kFlagStageGridFloor) != 0u;
    bool isWall = (object.materialFlags.x & kFlagStageGridWall) != 0u;
    bool isDeepRoom = (frame.roomParams.x > 0.5);
    float halfW = max(frame.stageDims.x * 0.5, 0.01);
    float panelSpan = isWall ? max(frame.stageDims.y, 0.01) : max(frame.stageDims.z, 0.01);

    // 6.4 mm dot pitch, 1.05 mm radius, crisp fwidth anti-aliased dots on pure #000000 OLED black
    constexpr float pitch = 0.0064;
    constexpr float dotRadius = 0.00105;

    float2 gridPos = in.uv / pitch;
    float2 cell = fract(gridPos + 0.5) - 0.5;
    float distMeters = length(cell) * pitch;
    float aa = max(fwidth(distMeters), 0.00016);
    float dotMask = 1.0 - smoothstep(dotRadius - aa, dotRadius + aa, distMeters);

    // Edge & horizon attenuation
    float edgeFade;
    if (isFloor && isDeepRoom) {
        // Deep Room: smooth radial horizon dissolve into infinite #000000 OLED depth behind the lid
        float deepDist = length(in.worldPos.xz - float2(0.0, 0.025));
        float horizonFade = smoothstep(0.24, 0.08, deepDist);
        float rearFade = smoothstep(-0.22, -0.02, in.worldPos.z);
        float frontFade = 1.0 - smoothstep(panelSpan - 0.010, panelSpan - 0.001, in.worldPos.z);
        edgeFade = saturate(horizonFade * (0.25 + 0.75 * rearFade) * frontFade);
    } else {
        // Soft outer bezel edge fade (keep crease v = 0 crisp & continuous!)
        float edgeX = 1.0 - smoothstep(halfW - 0.010, halfW - 0.001, abs(in.uv.x));
        float edgeFar = 1.0 - smoothstep(panelSpan - 0.010, panelSpan - 0.001, in.uv.y);
        edgeFade = saturate(edgeX * edgeFar);
    }

    // Radial coordinates centered on active content glowCenterStageXZ
    float2 glowXZ = frame.glowCenterAndParams.xy;
    float glowRadius = max(frame.glowCenterAndParams.z, 0.022);
    float3 accent = frame.accentAndLook.rgb;
    float isHolo = frame.accentAndLook.w;
    float time = frame.eyeStagePos.w;

    float distFromGlow;
    if (isFloor) {
        float2 floorPosXZ = isDeepRoom ? in.worldPos.xz : in.uv;
        distFromGlow = length(floorPosXZ - glowXZ);
    } else {
        // Project glow softly up the upright back wall above the crease
        float wallLift = in.uv.y * 1.15;
        distFromGlow = length(float2(in.uv.x - glowXZ.x, wallLift + glowXZ.y * 0.35));
    }

    float radialGlow = exp(-(distFromGlow * distFromGlow) / (glowRadius * glowRadius * 1.50));

    // Subtle animated floor beacon pulse ring in hologram mode
    float pulseRingBoost = 0.0;
    if (isFloor && isHolo > 0.5) {
        float pulsePhase = fract(time * 0.38);
        float pulseR = mix(0.008, glowRadius * 1.45, pulsePhase);
        float ringWidth = 0.0022;
        float ringDist = abs(distFromGlow - pulseR);
        float ringShape = exp(-(ringDist * ringDist) / (ringWidth * ringWidth));
        float ringFade = sin(pulsePhase * 3.14159265) * (1.0 - pulsePhase * 0.45);
        pulseRingBoost = ringShape * ringFade * 0.24;
    }

    // 8-tap Vogel-disc PCF cast shadow on both dotted floor and dotted upright wall
    float3 N = normalize(in.worldNormal);
    float3 L = normalize(frame.lightDirAndIntensity.xyz);
    float shadowRaw = sampleShadowPCF(in.shadowCoord, N, L, in.clipPos.xy, shadowMap, shadowSampler);
    // High-contrast cast shadow darkening across BOTH dots and lit floor pool (drops down to 0.15 in full shadow!)
    float shadowMin = mix(0.15, 0.28, isHolo);
    float shadowFactor = mix(shadowMin, 1.0, shadowRaw);

    // Crisp bright cool-white / ice-blue dots in Solid mode; electric cyan-blue dots in Hologram mode
    float3 solidDotCol = mix(float3(0.84, 0.90, 1.0), float3(0.76, 0.86, 1.0) + accent * 0.16, radialGlow * 0.28);
    float3 holoDotCol = mix(float3(0.20, 0.80, 1.0), accent * 0.80 + float3(0.24), radialGlow * 0.55);
    float3 dotColor = mix(solidDotCol, holoDotCol, isHolo);

    // Bright uniform dot visibility (0.78 base + subtle under-object boost)
    float dotVisibility = saturate(0.78 + 0.22 * radialGlow) * edgeFade;
    float3 dotsCol = dotColor * dotMask * dotVisibility * shadowFactor;

    // Luminous pedestal ring + subtle lit shadow floor pool directly under the sculpture (Solid & Hologram)
    float3 floorPoolCol = float3(0.0);
    float3 pedestalRingCol = float3(0.0);
    if (isFloor) {
        // Subtle radial under-glow floor pool (~0.14 peak inside glowRadius * 1.15) so cast shadows read vividly on OLED
        float poolRadius = glowRadius * 1.15;
        float poolFalloff = exp(-(distFromGlow * distFromGlow) / (poolRadius * poolRadius * 0.85));
        float contactDarken = mix(0.68, 1.0, smoothstep(0.0, glowRadius * 0.52, distFromGlow));
        float3 poolTint = mix(float3(0.56, 0.74, 0.96), accent * 0.58 + float3(0.42), 0.35);
        floorPoolCol = poolTint * poolFalloff * mix(0.14, 0.16, isHolo) * contactDarken * edgeFade * shadowFactor;

        // Crisp restrained circular pedestal ring (radius = glowRadius * 0.92)
        float pedRadius = glowRadius * 0.92;
        float pedWidth = 0.0016;
        float pedDist = abs(distFromGlow - pedRadius);
        float pedMask = exp(-(pedDist * pedDist) / (pedWidth * pedWidth));
        float3 ringTint = mix(float3(0.62, 0.86, 1.0), accent * 0.65 + float3(0.35), 0.45);
        pedestalRingCol = ringTint * pedMask * mix(0.42, 0.58, isHolo) * edgeFade * mix(0.36, 1.0, shadowRaw);
    }

    float3 holoPulseCol = accent * pulseRingBoost * edgeFade * shadowFactor;
    float3 finalCol = dotsCol + floorPoolCol + pedestalRingCol + holoPulseCol;

    return float4(finalCol, 1.0);
}

// MARK: - Solid Studio PBR Fragment Shader (+ Clipped Floor Reflections)

fragment float4 solidFragment(
    StageVertexOut in [[stage_in]],
    bool isFrontFace [[front_facing]],
    constant FrameUniforms &frame [[buffer(2)]],
    constant ObjectUniforms &object [[buffer(3)]],
    texture2d<float> albedoTex [[texture(0)]],
    texture2d<float> normalTex [[texture(1)]],
    texture2d<float> roughnessTex [[texture(2)]],
    texture2d<float> metallicTex [[texture(3)]],
    texture2d<float> emissiveTex [[texture(4)]],
    depth2d<float> shadowMap [[texture(5)]],
    sampler linearSampler [[sampler(0)]],
    sampler shadowSampler [[sampler(2)]]
) {
    float reflectionOpacity = object.pbrParams.z;
    if (reflectionOpacity > 0.0) {
        // Mirrored geometry sits below y = 0; discard anything protruding above the obsidian floor
        if (in.worldPos.y > 0.0001) {
            discard_fragment();
        }
        // In coplanar/vertical90 back-wall modes, keep floor reflections strictly in front of the crease (z >= 0)
        if (frame.roomParams.y > 0.5 && in.worldPos.z < 0.0) {
            discard_fragment();
        }
    }

    uint flags = object.materialFlags.x;

    // Clip full-body avatar geometry below emitter fadeMinY in Solid PBR preview (and reflected floor pass)
    if ((flags & kFlagClipBelowFadeMinY) != 0u) {
        float fadeMinY = object.holoTransmissionParams.x;
        float fadeMaxY = object.holoTransmissionParams.y;
        if (fadeMaxY > fadeMinY + 1e-5) {
            float effectiveY = (reflectionOpacity > 0.0) ? (-in.worldPos.y) : in.worldPos.y;
            if (effectiveY < fadeMinY) {
                discard_fragment();
            }
        }
    }

    float4 albedoSample = object.baseColor;
    if ((flags & kFlagUsesVertexColor) != 0u) {
        albedoSample *= in.color;
    }
    if ((flags & kFlagHasAlbedoTex) != 0u) {
        albedoSample *= albedoTex.sample(linearSampler, in.uv);
    }

    float alpha = saturate(albedoSample.a * object.emissiveAndOpacity.w);
    if ((flags & kFlagAlphaMask) != 0u) {
        if (alpha < object.pbrParams.w) {
            discard_fragment();
        }
        alpha = 1.0;
    } else if (alpha < 0.005) {
        discard_fragment();
    }

    float3 emissive = object.emissiveAndOpacity.rgb;
    if ((flags & kFlagHasEmissiveTex) != 0u) {
        emissive *= emissiveTex.sample(linearSampler, in.uv).rgb;
    }

    float3 finalColor;

    if ((flags & kFlagUnlit) != 0u) {
        finalColor = albedoSample.rgb + emissive;
    } else {
        float3 N = normalize(in.worldNormal);
        if (!isFrontFace) {
            N = -N;
        }

        if ((flags & kFlagHasNormalTex) != 0u) {
            float3 T = in.worldTangent.xyz - N * dot(in.worldTangent.xyz, N);
            float tLen = length(T);
            if (tLen > 1e-5) {
                T /= tLen;
                float3 B = cross(N, T) * (in.worldTangent.w < 0.0 ? -1.0 : 1.0);
                float3 mapN = normalTex.sample(linearSampler, in.uv).xyz * 2.0 - 1.0;
                N = normalize(T * mapN.x + B * mapN.y + N * mapN.z);
            }
        }

        float metallic = saturate(object.pbrParams.x);
        if ((flags & kFlagHasMetallicTex) != 0u) {
            // Supports both grayscale metallic maps and packed glTF ORM (blue = metallic)
            float4 mSample = metallicTex.sample(linearSampler, in.uv);
            metallic *= mSample.b;
        }

        float roughness = clamp(object.pbrParams.y, 0.05, 0.98);
        if ((flags & kFlagHasRoughnessTex) != 0u) {
            // Supports both grayscale roughness maps and packed glTF ORM (green = roughness)
            float4 rSample = roughnessTex.sample(linearSampler, in.uv);
            roughness = clamp(roughness * rSample.g, 0.05, 0.98);
        }

        float3 V = normalize(frame.eyeStagePos.xyz - in.worldPos);
        float NdotV = max(dot(N, V), 0.001);
        float3 albedo = albedoSample.rgb;
        float3 F0 = mix(float3(0.04), albedo, metallic);

        // Key light (directional overhead-front-right) with 8-tap PCF shadows
        float3 L = normalize(frame.lightDirAndIntensity.xyz);
        float NdotL = max(dot(N, L), 0.0);
        float shadow = (reflectionOpacity > 0.0)
            ? 1.0
            : sampleShadowPCF(in.shadowCoord, N, L, in.clipPos.xy, shadowMap, shadowSampler);

        float3 H = normalize(V + L);
        float NdotH = max(dot(N, H), 0.0);
        float HdotV = max(dot(H, V), 0.0);

        float D = distributionGGX(NdotH, roughness);
        float G = geometrySmith(NdotV, NdotL, roughness);
        float3 F = fresnelSchlick(HdotV, F0);

        float3 kD = (1.0 - F) * (1.0 - metallic);
        float3 diffuseKey = kD * albedo / 3.14159265;
        float3 specKey = (D * G * F) / max(4.0 * NdotV * NdotL, 0.001);
        float3 keyRadiance = float3(2.90, 2.86, 2.82);
        float3 directKey = (diffuseKey + specKey) * keyRadiance * NdotL * shadow;

        // Crisp cool side fill light (strong luminance separation between top, front, and side faces!)
        float3 sideFillDir = normalize(float3(-0.70, 0.25, 0.65));
        float sideNdotL = max(dot(N, sideFillDir), 0.0);
        float3 sideH = normalize(V + sideFillDir);
        float sideSpec = pow(max(dot(N, sideH), 0.0), mix(42.0, 8.0, roughness)) * (0.18 + 0.45 * metallic);
        float3 sideFillLight = (kD * albedo * 0.34 + F0 * sideSpec) * float3(0.68, 0.84, 1.0) * sideNdotL;

        // Crisp back-edge silhouette rim light carving solid forms cleanly off pure #000000 OLED black
        float3 backRimDir = normalize(float3(-0.32, 0.48, -0.82));
        float backRimNdotL = max(dot(N, backRimDir), 0.0);
        float rimFresnel = pow(1.0 - NdotV, 3.0);
        float3 backRimLight = (kD * albedo * 0.14 + F0 * 0.45) * float3(0.60, 0.82, 1.0) * (backRimNdotL * 0.6 + rimFresnel * 0.45);

        // Studio softbox environment reflection + crisp directional hemisphere ambient
        float3 R = reflect(-V, N);
        float3 envSpec = evaluateStudioEnvironment(R, roughness) * fresnelSchlick(NdotV, F0) * mix(1.15, 0.30, roughness);
        float hemi = 0.5 + 0.5 * N.y;
        float3 envDiffuse = kD * albedo * mix(float3(0.06, 0.07, 0.10), float3(0.28, 0.31, 0.36), hemi);

        // Strong floor contact AO grounding the sculpture cleanly at y = 0
        float heightAboveFloor = (reflectionOpacity > 0.0) ? max(-in.worldPos.y, 0.0) : max(in.worldPos.y, 0.0);
        float contactAO = mix(0.46, 1.0, smoothstep(0.0, 0.014, heightAboveFloor));

        float3 hdrColor = (directKey + sideFillLight + backRimLight + envDiffuse + envSpec) * contactAO + emissive;

        // Vibrant studio filmic tone mapping (crisp pearl whites & saturated cobalt/emerald/coral without muddy compression)
        float3 x = max(hdrColor, float3(0.0));
        finalColor = saturate((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14));
    }

    if (reflectionOpacity > 0.0) {
        float mirrorDepth = max(-in.worldPos.y, 0.0);
        float mirrorFade = exp(-mirrorDepth * 44.0) * reflectionOpacity;
        return float4(finalColor * mirrorFade, alpha * mirrorFade);
    }

    return float4(finalColor, alpha);
}

// MARK: - 2-Pass Depth-Prepass Hologram Shaders

fragment float4 hologramDepthFragment(
    StageVertexOut in [[stage_in]],
    constant ObjectUniforms &object [[buffer(3)]],
    texture2d<float> albedoTex [[texture(0)]],
    sampler linearSampler [[sampler(0)]]
) {
    uint flags = object.materialFlags.x;
    float alpha = object.baseColor.a * object.emissiveAndOpacity.w;
    if ((flags & kFlagUsesVertexColor) != 0u) {
        alpha *= in.color.a;
    }
    if ((flags & kFlagHasAlbedoTex) != 0u) {
        alpha *= albedoTex.sample(linearSampler, in.uv).a;
    }
    if ((flags & kFlagAlphaMask) != 0u) {
        if (alpha < object.pbrParams.w) {
            discard_fragment();
        }
    } else if (alpha < 0.05) {
        discard_fragment();
    }
    return float4(0.0);
}

fragment float4 hologramFragment(
    StageVertexOut in [[stage_in]],
    bool isFrontFace [[front_facing]],
    constant FrameUniforms &frame [[buffer(2)]],
    constant ObjectUniforms &object [[buffer(3)]],
    texture2d<float> albedoTex [[texture(0)]],
    sampler linearSampler [[sampler(0)]]
) {
    uint flags = object.materialFlags.x;
    float time = frame.eyeStagePos.w;

    float3 N = normalize(in.worldNormal);
    if (!isFrontFace) {
        N = -N;
    }
    float3 V = normalize(frame.eyeStagePos.xyz - in.worldPos);
    float ndotv = saturate(abs(dot(N, V)));

    // Crisp Fresnel holographic rim
    float fresnel = pow(1.0 - ndotv, 2.25);

    // 3D world-space horizontal scanlines (continuous across the physical fold crease!)
    float scanWave = sin(in.worldPos.y * 1600.0 - time * 5.0);
    float scanFine = sin(in.worldPos.y * 3200.0 + time * 2.2);
    float scanlines = 0.80 + 0.16 * scanWave + 0.04 * scanFine;

    // Gentle upward telemetry sweep
    float sweep = 0.90 + 0.10 * sin(in.worldPos.y * 95.0 - time * 2.4);

    // Choose hologram hue: custom override -> texture/vertex color -> default cyan volumetric glow
    float3 holoBase = float3(0.18, 0.88, 1.0);
    float baseAlpha = object.baseColor.a * object.emissiveAndOpacity.w;
    if ((flags & kFlagUsesVertexColor) != 0u) {
        baseAlpha *= in.color.a;
    }
    float4 texSample = float4(1.0);
    if ((flags & kFlagHasAlbedoTex) != 0u) {
        texSample = albedoTex.sample(linearSampler, in.uv);
        baseAlpha *= texSample.a;
    }

    if (object.hologramTintAndFlags.w > 0.5) {
        holoBase = object.hologramTintAndFlags.rgb;
    } else if ((flags & kFlagHasAlbedoTex) != 0u) {
        holoBase = mix(texSample.rgb * object.baseColor.rgb, float3(0.22, 0.90, 1.0), 0.28);
    } else if ((flags & kFlagUsesVertexColor) != 0u) {
        holoBase = mix(in.color.rgb * object.baseColor.rgb, float3(0.24, 0.92, 1.0), 0.22);
    } else {
        // Blend material tint slightly if strongly colored, else crisp cyan
        float chroma = max(max(object.baseColor.r, object.baseColor.g), object.baseColor.b) -
                       min(min(object.baseColor.r, object.baseColor.g), object.baseColor.b);
        holoBase = mix(float3(0.18, 0.88, 1.0), object.baseColor.rgb, saturate(chroma * 1.4));
    }

    if ((flags & kFlagAlphaMask) != 0u) {
        if (baseAlpha < object.pbrParams.w) {
            discard_fragment();
        }
        baseAlpha = 1.0;
    } else if (baseAlpha < 0.01) {
        discard_fragment();
    }

    float3 emissive = object.emissiveAndOpacity.rgb;
    float coreIntensity = 0.22 + 0.25 * ndotv;
    float rimIntensity = 1.25 * fresnel;

    float3 col = holoBase * (coreIntensity + rimIntensity) * scanlines * sweep + emissive * 0.85;
    // Highlight crisp bright rim crest
    col += float3(0.55, 0.96, 1.0) * pow(fresnel, 4.0) * 0.55 * scanlines;

    float outAlpha = saturate((0.18 + 0.72 * fresnel) * baseAlpha * (0.88 + 0.12 * scanWave));
    return float4(col, outAlpha);
}

// MARK: - Star Wars Emperor Live Hologram Transmission Shaders (Depth Prepass + Premultiplied Alpha)

fragment float4 avatarTransmissionDepthFragment(
    StageVertexOut in [[stage_in]],
    constant ObjectUniforms &object [[buffer(3)]],
    texture2d<float> albedoTex [[texture(0)]],
    sampler linearSampler [[sampler(0)]]
) {
    // Discard completely dissolved lower-bust fragments below emitter fade start (aligned with holoTransmissionFragment)
    float fadeMinY = object.holoTransmissionParams.x;
    float fadeMaxY = object.holoTransmissionParams.y;
    if (fadeMaxY > fadeMinY + 1e-5) {
        float baseT = saturate((in.worldPos.y - fadeMinY) / (fadeMaxY - fadeMinY));
        float baseMask = smoothstep(0.0, 1.0, baseT);
        if (baseMask < 0.008) {
            discard_fragment();
        }
    }

    uint flags = object.materialFlags.x;
    float alpha = object.baseColor.a * object.emissiveAndOpacity.w;
    if ((flags & kFlagUsesVertexColor) != 0u) {
        alpha *= in.color.a;
    }
    if ((flags & kFlagHasAlbedoTex) != 0u) {
        alpha *= albedoTex.sample(linearSampler, in.uv).a;
    }
    if ((flags & kFlagAlphaMask) != 0u) {
        if (alpha < object.pbrParams.w) {
            discard_fragment();
        }
    } else if (alpha < 0.05) {
        discard_fragment();
    }
    return float4(0.0);
}

fragment float4 holoTransmissionFragment(
    StageVertexOut in [[stage_in]],
    bool isFrontFace [[front_facing]],
    constant FrameUniforms &frame [[buffer(2)]],
    constant ObjectUniforms &object [[buffer(3)]],
    texture2d<float> albedoTex [[texture(0)]],
    texture2d<float> normalTex [[texture(1)]],
    texture2d<float> roughnessTex [[texture(2)]],
    texture2d<float> emissiveTex [[texture(4)]],
    sampler linearSampler [[sampler(0)]]
) {
    uint flags = object.materialFlags.x;
    float time = frame.eyeStagePos.w;

    float fadeMinY = object.holoTransmissionParams.x;
    float fadeMaxY = object.holoTransmissionParams.y;
    float coreOpacity = clamp(object.holoTransmissionParams.z, 0.20, 0.90);
    float rimBoost = max(object.holoTransmissionParams.w, 0.0);
    float glitchIntensity = saturate(object.holoTransmissionExtra.x);
    float isEyeOrMouth = object.holoTransmissionExtra.y;

    // 1. Smooth lower-bust emitter dissolve across baseFadeYRange (~10 mm above floor panel)
    float baseMask = 1.0;
    float dissolveGlow = 0.0;
    if (fadeMaxY > fadeMinY + 1e-5) {
        float baseT = saturate((in.worldPos.y - fadeMinY) / (fadeMaxY - fadeMinY));
        baseMask = smoothstep(0.0, 1.0, baseT);
        if (baseMask < 0.008) {
            discard_fragment();
        }
        float edgeWave = 0.65 + 0.35 * sin(in.worldPos.y * 2800.0 - time * 8.5);
        dissolveGlow = sin(baseT * 3.14159265) * (1.0 - baseT) * edgeWave;
    }

    // 2. Periodic brief horizontal transmission glitch wave + organic ±4% flicker
    float glitchCycle = fract(time * 0.21);
    float glitchWindow = smoothstep(0.0, 0.020, glitchCycle) * (1.0 - smoothstep(0.042, 0.088, glitchCycle));
    float glitchBandY = mix(0.006, 0.066, fract(time * 0.63));
    float bandDelta = (in.worldPos.y - glitchBandY) / 0.0038;
    float glitchBand = exp(-bandDelta * bandDelta) * glitchWindow * glitchIntensity;

    float2 sampleUV = in.uv;
    if (glitchBand > 0.005) {
        float jitter = sin(in.worldPos.y * 1100.0 + time * 44.0) * 0.005 * glitchBand * mix(1.0, 0.3, isEyeOrMouth);
        sampleUV.x += jitter;
    }
    float flicker = 1.0 + glitchIntensity * (0.025 * sin(time * 19.3) + 0.015 * sin(time * 47.1 + 1.37));

    // 3. Photographic albedo luminance with crisp S-curve contrast (preserves irises, pupils, brows, lashes, mouth depth)
    float4 albedoSample = object.baseColor;
    if ((flags & kFlagUsesVertexColor) != 0u) {
        albedoSample *= in.color;
    }
    if ((flags & kFlagHasAlbedoTex) != 0u) {
        albedoSample *= albedoTex.sample(linearSampler, sampleUV);
    }

    float srcAlpha = saturate(albedoSample.a * object.emissiveAndOpacity.w);
    if ((flags & kFlagAlphaMask) != 0u) {
        if (srcAlpha < object.pbrParams.w) {
            discard_fragment();
        }
        srcAlpha = 1.0;
    } else if (srcAlpha < 0.01) {
        discard_fragment();
    }

    float rawLuma = saturate(dot(albedoSample.rgb, float3(0.299, 0.587, 0.114)));
    float sCurveEye = smoothstep(0.04, 0.92, rawLuma);
    float sCurveFace = mix(rawLuma, smoothstep(0.06, 0.94, rawLuma), 0.70);
    float luma = mix(sCurveFace, sCurveEye, isEyeOrMouth);

    // 4. Tangent-space normal mapping & directional virtual key sculpting (nose bridge, cheekbones, brow & smile creases)
    float3 N = normalize(in.worldNormal);
    if (!isFrontFace) {
        N = -N;
    }
    if ((flags & kFlagHasNormalTex) != 0u) {
        float3 T = in.worldTangent.xyz - N * dot(in.worldTangent.xyz, N);
        float tLen = length(T);
        if (tLen > 1e-5) {
            T /= tLen;
            float3 B = cross(N, T) * (in.worldTangent.w < 0.0 ? -1.0 : 1.0);
            float3 mapN = normalTex.sample(linearSampler, sampleUV).xyz * 2.0 - 1.0;
            N = normalize(T * mapN.x + B * mapN.y + N * mapN.z);
        }
    }

    float aoFactor = 1.0;
    if ((flags & kFlagHasRoughnessTex) != 0u) {
        // Optional ORM red channel AO cavity darkening when packed texture is supplied
        float rAO = roughnessTex.sample(linearSampler, sampleUV).r;
        aoFactor = mix(0.72, 1.0, saturate(rAO));
    }

    float3 V = normalize(frame.eyeStagePos.xyz - in.worldPos);
    float ndotv = saturate(dot(N, V));

    float3 L = normalize(frame.lightDirAndIntensity.xyz);
    float halfLambert = saturate(dot(N, L) * 0.5 + 0.5);
    float keySculpt = pow(halfLambert, 1.38);

    float3 fillDir = normalize(float3(-0.62, 0.28, 0.73));
    float fillSculpt = saturate(dot(N, fillDir) * 0.5 + 0.5) * 0.26;
    float hemiCavity = mix(0.76, 1.04, saturate(N.y * 0.5 + 0.5));

    // Corneal / cheekbone specular catchlight
    float3 H = normalize(V + L);
    float specPower = mix(20.0, 72.0, isEyeOrMouth);
    float specGain = mix(0.18, 0.62, isEyeOrMouth);
    float catchlight = pow(saturate(dot(N, H)), specPower) * specGain * smoothstep(0.12, 0.55, rawLuma);

    // 5. Classic Star Wars Emperor cyan-blue transmission ramp + attenuated eye/mouth Fresnel rim
    float fresnel = pow(1.0 - ndotv, 2.75);
    float effectiveRim = fresnel * rimBoost * mix(1.0, 0.25, isEyeOrMouth);

    float3 deepCol = float3(0.05, 0.24, 0.56);
    float3 coreCol = float3(0.20, 0.68, 1.00);
    float3 hotRimCol = float3(0.72, 0.96, 1.00);
    if (object.hologramTintAndFlags.w > 0.5) {
        coreCol = mix(coreCol, object.hologramTintAndFlags.rgb, 0.45);
    }

    float shadedTone = saturate(luma * (0.28 + 0.88 * keySculpt + fillSculpt) * hemiCavity * aoFactor + catchlight);
    float3 bodyCol = mix(deepCol, coreCol, smoothstep(0.04, 0.60, shadedTone));
    bodyCol = mix(bodyCol, hotRimCol, smoothstep(0.60, 1.04, shadedTone));

    // 6. Cross-hinge continuous world-space Y scanlines + slow upward telemetry sweep
    float scanPrimary = sin(in.worldPos.y * 1950.0 - time * 5.2);
    float scanFine = sin(in.worldPos.y * 3900.0 + time * 1.9);
    float scanlines = 0.84 + 0.12 * scanPrimary + 0.04 * scanFine;
    float sweep = 0.92 + 0.08 * sin(in.worldPos.y * 115.0 - time * 2.1);

    float3 emissive = object.emissiveAndOpacity.rgb;
    if ((flags & kFlagHasEmissiveTex) != 0u) {
        emissive *= emissiveTex.sample(linearSampler, sampleUV).rgb;
    }

    float3 col = bodyCol * scanlines * sweep * flicker;
    col += hotRimCol * effectiveRim * (0.98 * scanlines);
    col += float3(0.36, 0.92, 1.00) * dissolveGlow * 0.85;
    col += hotRimCol * glitchBand * 0.48;
    col += emissive * 0.50;

    // 7. Premultiplied alpha output: ~0.42–0.62 in face core, ~0.85–0.96 on bright Fresnel rim crest
    float coreAlpha = coreOpacity * mix(0.80, 1.12, luma) * (0.90 + 0.10 * scanPrimary);
    float rimAlpha = effectiveRim * 0.56;
    float outAlpha = saturate((coreAlpha + rimAlpha + dissolveGlow * 0.34 + glitchBand * 0.16) * srcAlpha * baseMask);
    outAlpha = min(outAlpha, 0.96);

    return float4(col * outAlpha, outAlpha);
}

// MARK: - Unlit Wireframe / Lines Fragment Shader

fragment float4 wireframeFragment(
    StageVertexOut in [[stage_in]],
    constant FrameUniforms &frame [[buffer(2)]],
    constant ObjectUniforms &object [[buffer(3)]]
) {
    uint flags = object.materialFlags.x;
    float4 col = object.baseColor;
    if ((flags & kFlagUsesVertexColor) != 0u) {
        col *= in.color;
    }
    col.a *= object.emissiveAndOpacity.w;
    col.rgb += object.emissiveAndOpacity.rgb;

    // Slight boost in hologram mode for glowing telemetry lines
    float boost = mix(1.0, 1.18, frame.accentAndLook.w);
    return float4(col.rgb * boost, saturate(col.a));
}

// MARK: - Crisp 3D Floating Billboard Typography Shader

fragment float4 billboardFragment(
    StageVertexOut in [[stage_in]],
    constant ObjectUniforms &object [[buffer(3)]],
    texture2d<float> albedoTex [[texture(0)]],
    sampler clampSampler [[sampler(1)]]
) {
    float4 tex = albedoTex.sample(clampSampler, in.uv);
    float4 col = tex * object.baseColor;
    col.a *= object.emissiveAndOpacity.w;
    if (col.a < 0.01) {
        discard_fragment();
    }
    return col;
}

// MARK: - Floating Depth Motes Point Shaders

vertex MoteVertexOut moteVertex(
    uint vertexID [[vertex_id]],
    device const StageVertex *vertices [[buffer(0)]],
    constant FrameUniforms &frame [[buffer(2)]],
    constant ObjectUniforms &object [[buffer(3)]]
) {
    StageVertex v = vertices[vertexID];
    float time = frame.eyeStagePos.w;
    float phase = v.uvAndPad.x;
    float sizeScale = max(v.uvAndPad.y, 0.5);
    float speed = max(v.normal.x, 0.2);

    float3 pos = v.position.xyz;
    pos.x += sin(time * speed * 0.75 + phase) * 0.0018;
    pos.y += cos(time * speed * 0.90 + phase * 1.3) * 0.0022;
    pos.z += sin(time * speed * 0.60 + phase * 0.7) * 0.0016;

    float4 worldPos = object.modelMatrix * float4(pos, 1.0);
    float4 clipPos = frame.viewProjection * worldPos;

    MoteVertexOut out;
    out.clipPos = clipPos;
    float dist = max(clipPos.w, 0.12);
    out.pointSize = clamp((1.55 / dist) * sizeScale, 2.0, 7.5);
    out.color = v.color * object.baseColor;
    out.twinkle = 0.62 + 0.38 * sin(time * (1.2 + speed) + phase);
    return out;
}

fragment float4 moteFragment(
    MoteVertexOut in [[stage_in]],
    float2 pointCoord [[point_coord]],
    constant FrameUniforms &frame [[buffer(2)]]
) {
    float2 centered = pointCoord - float2(0.5);
    float r2 = dot(centered, centered);
    if (r2 > 0.25) {
        discard_fragment();
    }
    float falloff = exp(-r2 * 16.0);
    float isHolo = frame.accentAndLook.w;
    float3 tint = mix(float3(0.75, 0.85, 0.95), frame.accentAndLook.rgb, 0.65);
    float alpha = falloff * in.color.a * in.twinkle * mix(0.32, 0.58, isHolo);
    return float4(tint * in.color.rgb * 1.25, saturate(alpha));
}
