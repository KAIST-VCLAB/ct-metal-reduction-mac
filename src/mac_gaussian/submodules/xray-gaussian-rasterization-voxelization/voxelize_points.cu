/*
 * Original authors:
 *   Copyright (C) 2023 Inria GRAPHDECO research group (george.drettakis@inria.fr)
 *   Copyright (C) 2024 The Australian National University Prof. Hongdong Li's Lab
 */


#include <math.h>
#include <torch/extension.h>
#include <cstdio>
#include <sstream>
#include <iostream>
#include <tuple>
#include <stdio.h>
#include <cuda_runtime_api.h>
#include <memory>
#include "cuda_voxelizer/config.h"
#include "cuda_voxelizer/voxelizer.h"
#include <fstream>
#include <string>
#include <functional>
#include "rasterize_points.h"


std::function<char*(size_t N)> resizeFunctional2(torch::Tensor& t) {
    auto lambda = [&t](size_t N) {
        t.resize_({(long long)N});
		return reinterpret_cast<char*>(t.contiguous().data_ptr());
    };
    return lambda;
}

std::tuple<int, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
VoxelizeGaussiansCUDA(
	const torch::Tensor& means3D,
    const torch::Tensor& opacity,
	const torch::Tensor& opacities_res,  // cvpr
	const torch::Tensor& scales,
	const torch::Tensor& rotations,
	const float scale_modifier,
	const torch::Tensor& cov3D_precomp,
	const int nVoxel_x,
    const int nVoxel_y,
    const int nVoxel_z,
    const float sVoxel_x,
    const float sVoxel_y,
    const float sVoxel_z,
    const float center_x,
    const float center_y,
    const float center_z,
	const bool prefiltered,
	const torch::Tensor& mac_basis,
	const torch::Tensor& vol_mask,
	const torch::Tensor& vol_contrib_cnt,
	const torch::Tensor& vol_contrib_cnt_metal,
	const torch::Tensor& vol_contrib_move_vector,
	const torch::Tensor& vol_contrib_move_vector_metal,
	const bool debug)
{
	if (means3D.ndimension() != 2 || means3D.size(1) != 3) {
		AT_ERROR("means3D must have dimensions (num_points, 3)");
	}

	const int P = means3D.size(0);

    auto int_opts = means3D.options().dtype(torch::kInt32);
    auto float_opts = means3D.options().dtype(torch::kFloat32);

	torch::Tensor out_volume = torch::full({BHC_ETA_COUNT, nVoxel_x, nVoxel_y, nVoxel_z}, 0.0, float_opts);
	torch::Tensor radii = torch::full({P}, 0, means3D.options().dtype(torch::kInt32));
	
	torch::Device device(torch::kCUDA);
	torch::TensorOptions options(torch::kByte);
	torch::Tensor geomBuffer = torch::empty({0}, options.device(device));
	torch::Tensor binningBuffer = torch::empty({0}, options.device(device));
	torch::Tensor imgBuffer = torch::empty({0}, options.device(device));
	std::function<char*(size_t)> geomFunc = resizeFunctional2(geomBuffer);
	std::function<char*(size_t)> binningFunc = resizeFunctional2(binningBuffer);
	std::function<char*(size_t)> imgFunc = resizeFunctional2(imgBuffer);
	
	int rendered = 0;
	if(P != 0)
  	{
		rendered = CudaVoxelizer::Voxelizer::forward(
            geomFunc,
            binningFunc,
			imgFunc,
            P, 
			nVoxel_x, nVoxel_y, nVoxel_z,
			sVoxel_x, sVoxel_y, sVoxel_z,
			center_x, center_y, center_z,
            means3D.contiguous().data<float>(),
            opacity.contiguous().data<float>(), 
			opacities_res.contiguous().data<float>(),  // cvpr
            scales.contiguous().data_ptr<float>(),
            scale_modifier,
            rotations.contiguous().data_ptr<float>(),
            cov3D_precomp.contiguous().data<float>(), 
            prefiltered,
            out_volume.contiguous().data<float>(),
			mac_basis.contiguous().data<float>(),
			vol_mask.contiguous().data<bool>(),
			vol_contrib_cnt.contiguous().data<int>(),
			vol_contrib_cnt_metal.contiguous().data<int>(),
			vol_contrib_move_vector.contiguous().data<float>(),
			vol_contrib_move_vector_metal.contiguous().data<float>(),
			radii.contiguous().data<int>(),
            debug);
	}

	return std::make_tuple(rendered, out_volume, radii, geomBuffer, binningBuffer, imgBuffer);
}



std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
VoxelizeGaussiansBackwardCUDA(
	const torch::Tensor& means3D,
	const torch::Tensor& radii,
	const torch::Tensor& scales,
	const torch::Tensor& rotations,
	const float scale_modifier,
	const torch::Tensor& cov3D_precomp,
	const torch::Tensor& opacities_res,
    const torch::Tensor& dL_dout_color,
	const torch::Tensor& geomBuffer,
	const int R,
	const torch::Tensor& binningBuffer,
	const torch::Tensor& imageBuffer,
	const torch::Tensor& mac_basis,
	const int nVoxel_x,
    const int nVoxel_y,
    const int nVoxel_z,
    const float sVoxel_x,
    const float sVoxel_y,
    const float sVoxel_z,
    const float center_x,
    const float center_y,
    const float center_z,
	const bool debug)
{
	const int P = means3D.size(0);

	torch::Tensor dL_dmeans3D = torch::zeros({P, 3}, means3D.options());
	torch::Tensor dL_dmeans3D_norm = torch::zeros({P, 3}, means3D.options());
	torch::Tensor dL_dconic3D = torch::zeros({P, 6}, means3D.options());
	torch::Tensor dL_dopacity = torch::zeros({P, 1}, means3D.options());
	torch::Tensor dL_dopacities_res = torch::zeros({P, 1}, means3D.options());
	torch::Tensor dL_dcov3D = torch::zeros({P, 6}, means3D.options());
	torch::Tensor dL_dscales = torch::zeros({P, 3}, means3D.options());
	torch::Tensor dL_drotations = torch::zeros({P, 4}, means3D.options());

	if(P != 0)
	{   
		CudaVoxelizer::Voxelizer::backward(P, R,
		nVoxel_x, nVoxel_y, nVoxel_z,
		sVoxel_x, sVoxel_y, sVoxel_z,
		center_x, center_y, center_z,
		means3D.contiguous().data<float>(),
		scales.data_ptr<float>(),
		scale_modifier,
		rotations.data_ptr<float>(),
		cov3D_precomp.contiguous().data<float>(),
		opacities_res.contiguous().data<float>(),
		radii.contiguous().data<int>(),
		reinterpret_cast<char*>(geomBuffer.contiguous().data_ptr()),
		reinterpret_cast<char*>(binningBuffer.contiguous().data_ptr()),
		reinterpret_cast<char*>(imageBuffer.contiguous().data_ptr()),
		mac_basis.contiguous().data<float>(),
		dL_dout_color.contiguous().data<float>(),
		dL_dmeans3D_norm.contiguous().data<float>(),  
		dL_dconic3D.contiguous().data<float>(),  
		dL_dopacity.contiguous().data<float>(),
		dL_dopacities_res.contiguous().data<float>(),
		dL_dmeans3D.contiguous().data<float>(),
		dL_dcov3D.contiguous().data<float>(),
		dL_dscales.contiguous().data<float>(),
		dL_drotations.contiguous().data<float>(),
		debug);
	}

	return std::make_tuple(dL_dopacity, dL_dopacities_res, dL_dmeans3D, dL_dcov3D, dL_dscales, dL_drotations);
}