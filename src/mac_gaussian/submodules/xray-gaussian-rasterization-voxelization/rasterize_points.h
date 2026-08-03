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

#pragma once
#include <torch/extension.h>
#include <cstdio>
#include <tuple>
#include <string>

#define BHC_MAC_BASIS_COUNT		3	// depends on basis_MAC.npz + 1
#define BHC_ETA_COUNT			15	// 31

std::tuple<int, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
RasterizeGaussiansCUDA(	
	const torch::Tensor& bhc_gamma,
	const torch::Tensor& bhc_eta,
	const torch::Tensor& means3D,
    const torch::Tensor& opacity,
	const torch::Tensor& opacity_res,	
	const torch::Tensor& scales,
	const torch::Tensor& rotations,
	const float scene_scale_inverse,
	const float scale_modifier,
	const torch::Tensor& cov3D_precomp,
	const torch::Tensor& viewmatrix,
	const torch::Tensor& projmatrix,
	const float tan_fovx, 
	const float tan_fovy,
    const int image_height,
    const int image_width,
	const torch::Tensor& campos,
	const torch::Tensor& mac_basis,   // cvpr
	const bool prefiltered,
	const int mode,
	const bool debug);

// kschoi, one entry is added for grad_opacities_res
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
RasterizeGaussiansBackwardCUDA(
	const torch::Tensor& bhc_gamma,
	const torch::Tensor& bhc_eta,
	const torch::Tensor& means3D,
	const torch::Tensor& A,
	const torch::Tensor& B_k,
	const torch::Tensor& C_k,
	const torch::Tensor& D,
	const torch::Tensor& radii,
	const torch::Tensor& scales,
	const torch::Tensor& rotations,
	const float scale_modifier,
	const torch::Tensor& cov3D_precomp,
	const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
	const float tan_fovx, 
	const float tan_fovy,
    const torch::Tensor& dL_dout_color,
	const torch::Tensor& campos,
	const torch::Tensor& mac_basis,   // cvpr
	const torch::Tensor& geomBuffer,
	const int R,
	const torch::Tensor& binningBuffer,
	const torch::Tensor& imageBuffer,
	const int mode,
	const bool debug);
		
torch::Tensor markVisible(
		torch::Tensor& means3D,
		torch::Tensor& viewmatrix,
		torch::Tensor& projmatrix);


int getBhcEtaCount();	// kschoi
int getBhcMacBasisCount();   // cvpr