/*
 * Original authors:
 *   Copyright (C) 2023 Inria GRAPHDECO research group (george.drettakis@inria.fr)
 *   Copyright (C) 2024 The Australian National University Prof. Hongdong Li's Lab
 *
 * Additional modifications:
 *   Copyright (C) 2026 KAIST Visual Computing Lab
 *
 * Contact:
 *   Kiseok Choi <cks0605@gmail.com>
 */

#ifndef CUDA_RASTERIZER_BACKWARD_H_INCLUDED
#define CUDA_RASTERIZER_BACKWARD_H_INCLUDED

#include <cuda.h>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>

namespace BACKWARD
{
	void render(
		const dim3 grid, dim3 block,
		const uint2* ranges,
		const uint32_t* point_list,
		int W, int H,
		const float* bhc_gamma,
		const float* bhc_eta,
		const float* mac_basis,   // cvpr
		const float2* means2D,
		const float4* conic_opacity,
		const float* opacity_res,
		const float* mus,
		const uint32_t* n_contrib,
		const float* dL_dpixels,
		const float* A,
		const float* B_k,
		const float* C_k,
		const float* D,
		float3* dL_dmean2D,
		float4* dL_dconic2D,
		float* dL_dopacity,
		float* dL_dopacity_res,
		float* dL_dmu,
		float* dL_dbhc_eta,
		float* dL_dbhc_gamma
	);

	void preprocess(
		int P,
		const float3* means,
		const int* radii,
		const glm::vec3* scales,
		const glm::vec4* rotations,
		const float scale_modifier,
		const float* cov3Ds,
		const float* view,
		const float* proj,
		const float focal_x, float focal_y,
		const float tan_fovx, float tan_fovy,
		const glm::vec3* campos,
		const float3* dL_dmean2D,
		const float* dL_dconics,
		const float* dL_dmu,
		glm::vec3* dL_dmeans,
		float* dL_dcov3D,
		glm::vec3* dL_dscale,
		glm::vec4* dL_drot,
		const int mode);
}

#endif