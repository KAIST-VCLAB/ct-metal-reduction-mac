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

#ifndef cuda_voxelizer_FORWARD_H_INCLUDED
#define cuda_voxelizer_FORWARD_H_INCLUDED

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
		const float* opacities_res,   // cvpr
		const float* cov3D_precomp,
		const int nVoxel_x, int nVoxel_y, int nVoxel_z,
		const float sVoxel_x, float sVoxel_y, float sVoxel_z,
		const float center_x, float center_y, float center_z,
		int* radii,
		float3* means3D_norm,
		float* depths,
		float* cov3Ds,
		float* conic_opacity,
		// float* opacities_res_temp,   // cvpr
		const dim3 grid,
		uint32_t* tiles_touched,
		bool prefiltered
		);

	// Main rasterization method.
	void render(
		const dim3 grid, dim3 block,
		const uint2* ranges,
		const uint32_t* point_list,
		const int nVoxel_x, int nVoxel_y, int nVoxel_z,
		const float3* means3D_norm,
		const float* conic_opacity,
		const float* opacities_res,   // cvpr
		uint32_t* n_contrib,
		const float* mac_basis,
		const bool* vol_mask,
		int* vol_contrib_cnt,
		int* vol_contrib_cnt_metal,
		float* vol_contrib_move_vector,
		float* vol_contrib_move_vector_metal,
		float* out_volume);
}


#endif