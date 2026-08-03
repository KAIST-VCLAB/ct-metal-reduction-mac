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

#ifndef CUDA_RASTERIZER_FORWARD_H_INCLUDED
#define CUDA_RASTERIZER_FORWARD_H_INCLUDED

#include <cuda.h>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>

namespace FORWARD
{
	// Perform initial steps for each Gaussian prior to rasterization.
	void preprocess(int P, 
		const float* orig_points,
		const glm::vec3* scales,
		const float scale_modifier,
		const glm::vec4* rotations,
		const float* opacities,
		const float* opacities_res,
		const float* cov3D_precomp,
		const float* viewmatrix,
		const float* projmatrix,
		const glm::vec3* cam_pos,
		const int W, int H,
		const float focal_x, float focal_y,
		const float tan_fovx, float tan_fovy,
		int* radii,
		float2* points_xy_image,
		float* depths,
		float* cov3Ds,
		float4* conic_opacity,
		float* opacity_res,
		float* mus,
		const dim3 grid,
		uint32_t* tiles_touched,
		bool prefiltered,
		const int mode
		);

	// Main rasterization method.
	void render(
		const dim3 grid, dim3 block,
		const uint2* ranges,
		const uint32_t* point_list,
		const float scene_scale_inverse,
		int W, int H,
		const float* bhc_gamma,
		const float* bhc_eta,
		const float* mac_basis,   // cvpr
		const float2* points_xy_image,
		const float4* conic_opacity,
		const float* opacity_res,
		const float* mus,
		uint32_t* n_contrib,
		float* out_color,
		float* out_A,
		float* out_B_k,
		float* out_C_k,
		float* out_D
	);
}


#endif