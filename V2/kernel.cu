#include "cuda_fp16.h"
#include "cuda_runtime.h"
#include <stdio.h>
#include "common.h"
#include "grid_layout.h"
#include <mpi.h>
#include <iostream>
#include "outputfunc.h"
#define PI 3.1415926535
#define e 2.718281828
#define NL 200
#define m 5    
#define MM 1    
#define BLOCK_SIZE_X 16
#define BLOCK_SIZE_Y 8
#define BLOCK_SIZE_Z 1
//half parameter
#define d_Cvwp1 1.0
#define d_Cvwp2 1.0
#define d_Cvwp3 1.0
#define d_Cvup1 1.0
#define d_Cvup2 1.0
#define d_Cpp1 0.01
#define d_Cpp2 0.01
#define d_Csp1 0.01
#define d_Csp2 0.01
#define d_Csp3 0.01
#define d_Csp4 0.01
#define d_Cpmll 100.0
#define PI 3.1415926535 
#define MAX_REQUESTS 100
#define CUDA_CHECK(call)                                                         \
	do                                                                           \
	{                                                                            \
		cudaError_t result = call;                                               \
		if (result != cudaSuccess)                                               \
		{                                                                        \
			std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << ": " \
					  << cudaGetErrorString(result) << std::endl;                \
			exit(EXIT_FAILURE);                                                  \
		}                                                                        \
	} while (0)
//------------------------------------------------------------------------------------------------------------------
//pack and unpack halo
__global__ void gather_halo_yz(data_t *model, data_t *halo, int x, int part) {
	int iy = threadIdx.y + blockIdx.y * blockDim.y;
	int iz = threadIdx.z + blockIdx.z * blockDim.z;
	if (iy >= grid::owned_y || iz >= grid::slab_depth) return;
	const int face = iz * grid::owned_y + iy;
	const int cell = ((1 + part * grid::slab_depth + iz) * grid::pitch_y + (iy + 1)) * grid::pitch_x + x;
	halo[face] = model[cell];
}

__global__ void gather_halo_xz(data_t *model, data_t *halo, int y, int part) {
	int ix = threadIdx.x + blockIdx.x * blockDim.x;
	int iz = threadIdx.z + blockIdx.z * blockDim.z;
	if (ix >= grid::owned_x || iz >= grid::slab_depth) return;
	const int face = iz * grid::owned_x + ix;
	const int cell = ((1 + part * grid::slab_depth + iz) * grid::pitch_y + y) * grid::pitch_x + (ix + 1);
	halo[face] = model[cell];
}

__global__ void gather_halo_xy(data_t *model, data_t *halo, int z) {
	int ix = threadIdx.x + blockIdx.x * blockDim.x;
	int iy = threadIdx.y + blockIdx.y * blockDim.y;
	if (ix >= grid::owned_x || iy >= grid::owned_y) return;
	const int face = iy * grid::owned_x + ix;
	const int cell = (z * grid::pitch_y + (iy + 1)) * grid::pitch_x + (ix + 1);
	halo[face] = model[cell];
}

__global__ void scatter_halo_yz(data_t *model, data_t *halo, int x, int part) {
	int iy = threadIdx.y + blockIdx.y * blockDim.y;
	int iz = threadIdx.z + blockIdx.z * blockDim.z;
	if (iy >= grid::owned_y || iz >= grid::slab_depth) return;
	const int face = iz * grid::owned_y + iy;
	const int cell = ((1 + part * grid::slab_depth + iz) * grid::pitch_y + (iy + 1)) * grid::pitch_x + x;
	model[cell] = halo[face];
}

__global__ void scatter_halo_xz(data_t *model, data_t *halo, int y, int part) {
	int ix = threadIdx.x + blockIdx.x * blockDim.x;
	int iz = threadIdx.z + blockIdx.z * blockDim.z;
	if (ix >= grid::owned_x || iz >= grid::slab_depth) return;
	const int face = iz * grid::owned_x + ix;
	const int cell = ((1 + part * grid::slab_depth + iz) * grid::pitch_y + y) * grid::pitch_x + (ix + 1);
	model[cell] = halo[face];
}

__global__ void scatter_halo_xy(data_t *model, data_t *halo, int z) {
	int ix = threadIdx.x + blockIdx.x * blockDim.x;
	int iy = threadIdx.y + blockIdx.y * blockDim.y;
	if (ix >= grid::owned_x || iy >= grid::owned_y) return;
	const int face = iy * grid::owned_x + ix;
	const int cell = (z * grid::pitch_y + (iy + 1)) * grid::pitch_x + (ix + 1);
	model[cell] = halo[face];
}

// The owning rank launches one thread for the monopole.
__global__ void Source(data_t *txx, data_t *tyy, data_t *tzz, float amplitude, int cell) {
	txx[cell] = (float)txx[cell] + amplitude;
	tyy[cell] = (float)tyy[cell] + amplitude;
	tzz[cell] = (float)tzz[cell] + amplitude;
}

//computer velocity
__global__ void FD_V(data_t* vux, data_t* vuy, data_t* vuz,
	data_t* txx, data_t* tyy, data_t* tzz, data_t* txz, data_t* txy, data_t* tyz,
	data_t* pmlxSxx, data_t* pmlySxy, data_t* pmlzSxz, data_t* pmlxSxy, data_t* pmlySyy, data_t* pmlzSyz, data_t* pmlxSxz, data_t* pmlySyz, data_t* pmlzSzz,
	data_t* SXxx, data_t* SXxy, data_t* SXxz, data_t* SYxy, data_t* SYyy, data_t* SYyz, data_t* SZxz, data_t* SZyz, data_t* SZzz,
	data_t* e_dxi, data_t* dxi, data_t* e_dxi2, data_t* dxi2, data_t* e_dyj, data_t* dyj, data_t* e_dyj2, data_t* dyj2, data_t* e_dzk, data_t* dzk, data_t* dzk2, data_t* e_dzk2,
	data_t* ss, data_t* vwx, data_t* vwy, data_t* vwz, data_t* vwx2, data_t* vwy2, data_t* vwz2, data_t* SXss, data_t* SYss, data_t* SZss, data_t* pmlxss, data_t* pmlyss, data_t* pmlzss,
	data_t* VelocityWParameter1x, data_t* VelocityWParameter1y, data_t* VelocityWParameter1z, data_t* VelocityWParameter2x, data_t* VelocityWParameter2y, data_t* VelocityWParameter2z, data_t* VelocityWParameter3x, data_t* VelocityWParameter3y, data_t* VelocityWParameter3z,
	data_t* VelocityUParameter1x, data_t* VelocityUParameter1y, data_t* VelocityUParameter1z, data_t* VelocityUParameter2x, data_t* VelocityUParameter2y, data_t* VelocityUParameter2z, float DT, int nxt, int nyt, int nzt, int partIndex, grid::Bounds bounds)
{
	float x1, x2, x3;
	float z1, z2, z3;
	float y1, y2, y3;
	float s1, s2, s3;
	float H = 100;
	int ix = 1 + threadIdx.x + blockIdx.x * blockDim.x;
	int iy = 1 + threadIdx.y + blockIdx.y * blockDim.y;
	int slab_z = threadIdx.z + blockIdx.z * blockDim.z;
	int iz = 1 + partIndex * nzt + slab_z;
	if (slab_z >= nzt || ix < bounds.x_begin || ix >= bounds.x_end ||
	    iy < bounds.y_begin || iy >= bounds.y_end || iz < bounds.z_begin || iz >= bounds.z_end) return;

	const int offset = (iz * nyt + iy) * nxt + ix;
	const int offset_b = offset - nxt * nyt;
	const int offset_u = offset + nxt * nyt;
	const int offset_h = offset - nxt;
	const int offset_q = offset + nxt;
	const int offset_l = offset - 1;
	const int offset_r = offset + 1;

	x1 = ((float)txx[offset_r] - (float)txx[offset]) * H;
	x2 = ((float)txy[offset] - (float)txy[offset_h]) * H;
	x3 = ((float)txz[offset] - (float)txz[offset_b]) * H;
	s1 = ((float)ss[offset_r] - (float)ss[offset]) * H;

	y1 = ((float)tyy[offset_q] - (float)tyy[offset]) * H;
	y2 = ((float)txy[offset] - (float)txy[offset_l]) * H;
	y3 = ((float)tyz[offset] - (float)tyz[offset_b]) * H;
	s2 = ((float)ss[offset_q] - (float)ss[offset]) * H;

	z1 = ((float)tzz[offset_u] - (float)tzz[offset]) * H;
	z2 = ((float)txz[offset] - (float)txz[offset_l]) * H;
	z3 = ((float)tyz[offset] - (float)tyz[offset_h]) * H;
	s3 = ((float)ss[offset_u] - (float)ss[offset]) * H;


	pmlxSxx[offset] = (float)pmlxSxx[offset] * (float)e_dxi2[offset] * d_Cpmll + (-DT * (float)dxi2[offset] * d_Cpmll * 0.5) * ((float)e_dxi2[offset] * d_Cpmll * (float)SXxx[offset] + x1);
	pmlySxy[offset] = (float)pmlySxy[offset] * (float)e_dyj[offset] * d_Cpmll + (-DT * (float)dyj[offset] * d_Cpmll * 0.5) * ((float)e_dyj[offset] * d_Cpmll * (float)SXxy[offset] + x2);
	pmlzSxz[offset] = (float)pmlzSxz[offset] * (float)e_dzk[offset] * d_Cpmll + (-DT * (float)dzk[offset] * d_Cpmll * 0.5) * ((float)e_dzk[offset] * d_Cpmll * (float)SXxz[offset] + x3);
	pmlxss[offset] = (float)pmlxss[offset] * (float)e_dxi2[offset] * d_Cpmll + (-DT * (float)dxi2[offset] * d_Cpmll * 0.5) * ((float)e_dxi2[offset] * d_Cpmll * (float)SXss[offset] + s1);
	SXxx[offset] = x1; SXxy[offset] = x2; SXxz[offset] = x3; SXss[offset] = s1;
	x1 = x1 + (float)pmlxSxx[offset];
	x2 = x2 + (float)pmlySxy[offset];
	x3 = x3 + (float)pmlzSxz[offset];
	s1 = s1 + (float)pmlxss[offset];

	pmlxSxy[offset] = (float)pmlxSxy[offset] * (float)e_dxi[offset] * d_Cpmll + (-DT * (float)dxi[offset] * d_Cpmll * 0.5) * ((float)e_dxi[offset]  * d_Cpmll* (float)SYxy[offset] + y2);
	pmlySyy[offset] = (float)pmlySyy[offset] * (float)e_dyj2[offset] * d_Cpmll + (-DT * (float)dyj2[offset]  * d_Cpmll* 0.5) * ((float)e_dyj2[offset]  * d_Cpmll* (float)SYyy[offset] + y1);
	pmlzSyz[offset] = (float)pmlzSyz[offset] * (float)e_dzk[offset] * d_Cpmll + (-DT * (float)dzk[offset] * d_Cpmll * 0.5) * ((float)e_dzk[offset] * d_Cpmll * (float)SYyz[offset] + y3);
	pmlyss[offset] = (float)pmlyss[offset] * (float)e_dyj2[offset] * d_Cpmll + (-DT * (float)dyj2[offset] * d_Cpmll * 0.5) * ((float)e_dyj2[offset]  * d_Cpmll* (float)SYss[offset] + s2);
	SYxy[offset] = y2; SYyy[offset] = y1; SYyz[offset] = y3; SYss[offset] = s2;
	y2 = y2 + (float)pmlxSxy[offset];
	y1 = y1 + (float)pmlySyy[offset];
	y3 = y3 + (float)pmlzSyz[offset];
	s2 = s2 + (float)pmlyss[offset];

	pmlxSxz[offset] = (float)pmlxSxz[offset] * (float)e_dxi[offset] * d_Cpmll + (-DT * (float)dxi[offset] * d_Cpmll * 0.5) * ((float)e_dxi[offset]  * d_Cpmll* (float)SZxz[offset] + z2);
	pmlySyz[offset] = (float)pmlySyz[offset] * (float)e_dyj[offset] * d_Cpmll + (-DT * (float)dyj[offset] * d_Cpmll * 0.5) * ((float)e_dyj[offset] * d_Cpmll * (float)SZyz[offset] + z3);
	pmlzSzz[offset] = (float)pmlzSzz[offset] * (float)e_dzk2[offset] * d_Cpmll + (-DT * (float)dzk2[offset] * d_Cpmll * 0.5) * ((float)e_dzk2[offset] * d_Cpmll * (float)SZzz[offset] + z1);
	pmlzss[offset] = (float)pmlzss[offset] * (float)e_dzk2[offset] * d_Cpmll + (-DT * (float)dzk2[offset]  * d_Cpmll* 0.5) * ((float)e_dzk2[offset]  * d_Cpmll* (float)SZss[offset] + s3);
	SZxz[offset] = z2; SZyz[offset] = z3; SZzz[offset] = z1; SZss[offset] = s3;
	z2 = z2 + (float)pmlxSxz[offset];
	z3 = z3 + (float)pmlySyz[offset];
	z1 = z1 + (float)pmlzSzz[offset];
	s3 = s3 + (float)pmlzss[offset];

	vwx[offset] = d_Cvwp1 * (float)VelocityWParameter1x[offset] * (float)vwx[offset] - d_Cvwp2 * (float)VelocityWParameter2x[offset] * (x1 + x2 + x3) - d_Cvwp3 * (float)VelocityWParameter3x[offset] * s1;
	vwy[offset] = d_Cvwp1 * (float)VelocityWParameter1y[offset] * (float)vwy[offset] - d_Cvwp2 * (float)VelocityWParameter2y[offset] * (y1 + y2 + y3) - d_Cvwp3 * (float)VelocityWParameter3y[offset] * s2;
	vwz[offset] = d_Cvwp1 * (float)VelocityWParameter1z[offset] * (float)vwz[offset] - d_Cvwp2 * (float)VelocityWParameter2z[offset] * (z1 + z2 + z3) - d_Cvwp3 * (float)VelocityWParameter3z[offset] * s3;


	vux[offset] = (float)vux[offset] + d_Cvup1 * (float)VelocityUParameter1x[offset] * (x1 + x2 + x3) - d_Cvup2 * (float)VelocityUParameter2x[offset] * ((float)vwx[offset] - (float)vwx2[offset]);
	vuy[offset] = (float)vuy[offset] + d_Cvup1 * (float)VelocityUParameter1y[offset] * (y1 + y2 + y3) - d_Cvup2 * (float)VelocityUParameter2y[offset] * ((float)vwy[offset] - (float)vwy2[offset]);
	vuz[offset] = (float)vuz[offset] + d_Cvup1 * (float)VelocityUParameter1z[offset] * (z1 + z2 + z3) - d_Cvup2 * (float)VelocityUParameter2z[offset] * ((float)vwz[offset] - (float)vwz2[offset]);
	vwx2[offset] = vwx[offset]; vwy2[offset] = vwy[offset]; vwz2[offset] = vwz[offset];
}



//------------------------------------------------------------------------------------------------------------------
//computer stress
__global__ void FD_T(data_t* vux, data_t* vuy, data_t* vuz, data_t* txx, data_t* tzz, data_t* tyy, data_t* txz, data_t* txy, data_t* tyz,
	data_t* pmlxVux, data_t* pmlyVuy, data_t* pmlzVuz, data_t* pmlxVuy, data_t* pmlyVux, data_t* pmlyVuz, data_t* pmlzVuy, data_t* pmlzVux, data_t* pmlxVuz,
	data_t* Vuxx, data_t* Vuxy, data_t* Vuxz, data_t* Vuyx, data_t* Vuyy, data_t* Vuyz, data_t* Vuzx, data_t* Vuzy, data_t* Vuzz,
	data_t* e_dxi, data_t* dxi, data_t* e_dxi2, data_t* dxi2, data_t* e_dyj2, data_t* dyj2, data_t* e_dyj, data_t* dyj, data_t* dzk2, data_t* e_dzk2, data_t* e_dzk, data_t* dzk,
	data_t* Vwxx, data_t* Vwyy, data_t* Vwzz, data_t* vwx, data_t* vwy, data_t* vwz, data_t* ss, data_t* pmlxVwx, data_t* pmlyVwy, data_t* pmlzVwz,
	data_t* PressParameter1, data_t* PressParameter2, data_t* StressParameter1, data_t* StressParameter2, data_t* StressParameter3, data_t* StressParameterxy, data_t* StressParameterxz, data_t* StressParameteryz, float DT, int nxt, int nyt, int nzt, int partIndex, grid::Bounds bounds)
{
	float uxx, uyy, uzz;
	float uxy, uxz, uyx, uyz, uzx, uzy;
	float wx, wy, wz;
	float H = 100;
	int ix = 1 + threadIdx.x + blockIdx.x * blockDim.x;
	int iy = 1 + threadIdx.y + blockIdx.y * blockDim.y;
	int slab_z = threadIdx.z + blockIdx.z * blockDim.z;
	int iz = 1 + partIndex * nzt + slab_z;
	if (slab_z >= nzt || ix < bounds.x_begin || ix >= bounds.x_end ||
	    iy < bounds.y_begin || iy >= bounds.y_end || iz < bounds.z_begin || iz >= bounds.z_end) return;

	const int offset = (iz * nyt + iy) * nxt + ix;
	const int offset_b = offset - nxt * nyt;
	const int offset_u = offset + nxt * nyt;
	const int offset_h = offset - nxt;
	const int offset_q = offset + nxt;
	const int offset_l = offset - 1;
	const int offset_r = offset + 1;

	uxx = ((float)vux[offset] - (float)vux[offset_l]) * H;
	uyy = ((float)vuy[offset] - (float)vuy[offset_h]) * H;
	uzz = ((float)vuz[offset] - (float)vuz[offset_b]) * H;

	wx = ((float)vwx[offset] - (float)vwx[offset_l]) * H;
	wy = ((float)vwy[offset] - (float)vwy[offset_h]) * H;
	wz = ((float)vwz[offset] - (float)vwz[offset_b]) * H;

	uxy = ((float)vux[offset_q] - (float)vux[offset]) * H;
	uyx = ((float)vuy[offset_r] - (float)vuy[offset]) * H;

	uxz = ((float)vux[offset_u] - (float)vux[offset]) * H;
	uzx = ((float)vuz[offset_r] - (float)vuz[offset]) * H;

	uyz = ((float)vuy[offset_u] - (float)vuy[offset]) * H;
	uzy = ((float)vuz[offset_q] - (float)vuz[offset]) * H;



	pmlxVux[offset] = (float)pmlxVux[offset] * (float)e_dxi[offset] * d_Cpmll + (-DT * (float)dxi[offset] * d_Cpmll * 0.5) * ((float)e_dxi[offset] * d_Cpmll * (float)Vuxx[offset] + uxx);
	pmlyVuy[offset] = (float)pmlyVuy[offset] * (float)e_dyj[offset] * d_Cpmll + (-DT * (float)dyj[offset] * d_Cpmll * 0.5) * ((float)e_dyj[offset] * d_Cpmll * (float)Vuyy[offset] + uyy);
	pmlzVuz[offset] = (float)pmlzVuz[offset] * (float)e_dzk[offset] * d_Cpmll + (-DT * (float)dzk[offset] * d_Cpmll * 0.5) * ((float)e_dzk[offset] * d_Cpmll * (float)Vuzz[offset] + uzz);
	Vuxx[offset] = uxx; Vuyy[offset] = uyy; Vuzz[offset] = uzz;
	uxx = uxx + (float)pmlxVux[offset];
	uyy = uyy + (float)pmlyVuy[offset];
	uzz = uzz + (float)pmlzVuz[offset];


	pmlxVwx[offset] = (float)pmlxVwx[offset] * (float)e_dxi[offset] * d_Cpmll + (-DT * (float)dxi[offset] * d_Cpmll * 0.5) * ((float)e_dxi[offset] * d_Cpmll * (float)Vwxx[offset] + wx);
	pmlyVwy[offset] = (float)pmlyVwy[offset] * (float)e_dyj[offset] * d_Cpmll + (-DT * (float)dyj[offset] * d_Cpmll * 0.5) * ((float)e_dyj[offset] * d_Cpmll * (float)Vwyy[offset] + wy);
	pmlzVwz[offset] = (float)pmlzVwz[offset] * (float)e_dzk[offset] * d_Cpmll + (-DT * (float)dzk[offset] * d_Cpmll * 0.5) * ((float)e_dzk[offset] * d_Cpmll * (float)Vwzz[offset] + wz);
	Vwxx[offset] = wx; Vwyy[offset] = wy; Vwzz[offset] = wz;
	wx = wx + (float)pmlxVwx[offset];
	wy = wy + (float)pmlyVwy[offset];
	wz = wz + (float)pmlzVwz[offset];

	pmlxVuy[offset] = (float)pmlxVuy[offset] * (float)e_dyj2[offset] * d_Cpmll + (-DT * (float)dyj2[offset] * d_Cpmll * 0.5) * ((float)e_dyj2[offset] * d_Cpmll * (float)Vuxy[offset] + uxy);
	pmlyVux[offset] = (float)pmlyVux[offset] * (float)e_dxi2[offset] * d_Cpmll + (-DT * (float)dxi2[offset] * d_Cpmll * 0.5) * ((float)e_dxi2[offset] * d_Cpmll * (float)Vuyx[offset] + uyx);
	Vuxy[offset] = uxy; Vuyx[offset] = uyx;
	uxy = uxy + (float)pmlxVuy[offset];
	uyx = uyx + (float)pmlyVux[offset];

	pmlxVuz[offset] = (float)pmlxVuz[offset] * (float)e_dzk2[offset] * d_Cpmll + (-DT * (float)dzk2[offset] * d_Cpmll * 0.5) * ((float)e_dzk2[offset] * d_Cpmll * (float)Vuxz[offset] + uxz);
	pmlzVux[offset] = (float)pmlzVux[offset] * (float)e_dxi2[offset] * d_Cpmll + (-DT * (float)dxi2[offset] * d_Cpmll * 0.5) * ((float)e_dxi2[offset] * d_Cpmll * (float)Vuzx[offset] + uzx);
	Vuxz[offset] = uxz; Vuzx[offset] = uzx;
	uxz = uxz + (float)pmlxVuz[offset];
	uzx = uzx + (float)pmlzVux[offset];

	pmlyVuz[offset] = (float)pmlyVuz[offset] * (float)e_dzk2[offset] * d_Cpmll + (-DT * (float)dzk2[offset] * d_Cpmll * 0.5) * ((float)e_dzk2[offset] * d_Cpmll * (float)Vuyz[offset] + uyz);
	pmlzVuy[offset] = (float)pmlzVuy[offset] * (float)e_dyj2[offset] * d_Cpmll + (-DT * (float)dyj2[offset] * d_Cpmll * 0.5) * ((float)e_dyj2[offset] * d_Cpmll * (float)Vuzy[offset] + uzy);
	Vuzy[offset] = uzy; Vuyz[offset] = uyz;
	uyz = uyz + (float)pmlyVuz[offset];
	uzy = uzy + (float)pmlzVuy[offset];

	ss[offset] = (float)ss[offset] - d_Cpp1 * (float)PressParameter1[offset] * (uxx + uyy + uzz) - d_Cpp2 * (float)PressParameter2[offset] * (wx + wy + wz);
	txx[offset] = (float)txx[offset] + d_Csp1 * (float)StressParameter1[offset] * (uyy + uzz) + d_Csp2 * (float)StressParameter2[offset] * uxx + d_Csp3 * (float)StressParameter3[offset] * (wx + wy + wz);
	tyy[offset] = (float)tyy[offset] + d_Csp1 * (float)StressParameter1[offset] * (uxx + uzz) + d_Csp2 * (float)StressParameter2[offset] * uyy + d_Csp3 * (float)StressParameter3[offset] * (wx + wy + wz);
	tzz[offset] = (float)tzz[offset] + d_Csp1 * (float)StressParameter1[offset] * (uxx + uyy) + d_Csp2 * (float)StressParameter2[offset] * uzz + d_Csp3 * (float)StressParameter3[offset] * (wx + wy + wz);
	txy[offset] = (float)txy[offset] + d_Csp4 * (float)StressParameterxy[offset] * (uxy + uyx);
	tyz[offset] = (float)tyz[offset] + d_Csp4 * (float)StressParameteryz[offset] * (uyz + uzy);
	txz[offset] = (float)txz[offset] + d_Csp4 * (float)StressParameterxz[offset] * (uxz + uzx);
}


//-------------------------------------------------------------------------------------------------------------------------------
//send and recive halo 
void Send_halo_top_V(int myid, int *coord, blockInfo *block_info, MPI_Request *req_send, MPI_Request *req_recv, int *send_count, int *recv_count, int up, int down, int back, int forward, int left, int right, MPI_Comm MCW, int nxt, int nyt, int nzt){

	int Xmax = PX;
	int Ymax = PY;
	int Zmax = PZ;
	if(coord[2] != Zmax - 1){
		MPI_Isend(block_info->halo_Vuz_up_pack, (nxt * nyt) * 2, MPI_BYTE, up, 7, MCW, &req_send[(*send_count)++]);
		MPI_Isend(block_info->halo_Vwz_up_pack, (nxt * nyt) * 2, MPI_BYTE, up, 23, MCW, &req_send[(*send_count)++]);
	}
	
	//��寥��桃痍瞉嗆�中�函�瘚朱�箏��‘�桃痔�蝤賣耨��n���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[1] != 0){

		MPI_Isend(block_info->halo_Vux_back_top_pack, (nxt * nzt) * 2, MPI_BYTE, back, 6, MCW, &req_send[(*send_count)++]);
		MPI_Isend(block_info->halo_Vuz_back_top_pack, (nxt * nzt) * 2, MPI_BYTE, back, 10, MCW, &req_send[(*send_count)++]);
	}
	//��寥��桃痍瞉嗆��典坐嚙???憯蕭??敶曄��?寡�ax���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[1] != Ymax - 1){
		MPI_Isend(block_info->halo_Vuy_front_top_pack, (nxt * nzt) * 2, MPI_BYTE, forward, 9, MCW, &req_send[(*send_count)++]);
		MPI_Isend(block_info->halo_Vwy_front_top_pack, (nxt * nzt) * 2, MPI_BYTE, forward, 22, MCW, &req_send[(*send_count)++]);
	}
	//��寥��桃痍瞉嗆��抒盔嚙???憯蕭??敶曄��?寡�in���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[0] != 0){
		MPI_Isend(block_info->halo_Vuy_left_top_pack, (nyt * nzt) * 2, MPI_BYTE, left, 2, MCW, &req_send[(*send_count)++]);
		MPI_Isend(block_info->halo_Vuz_left_top_pack, (nyt * nzt) * 2, MPI_BYTE, left, 4, MCW, &req_send[(*send_count)++]);
	}
	//��寥��桃痍瞉嗆��抒盔嚙???憯蕭??敶曄��?寡�ax���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[0] != Xmax - 1){
		MPI_Isend(block_info->halo_Vux_right_top_pack, (nyt * nzt) * 2, MPI_BYTE, right, 1, MCW, &req_send[(*send_count)++]);
		MPI_Isend(block_info->halo_Vwx_right_top_pack, (nyt * nzt) * 2, MPI_BYTE, right, 21, MCW, &req_send[(*send_count)++]);
	}
}

void Recv_halo_top_V(int myid, int *coord, blockInfo *block_info, MPI_Request *req_send, MPI_Request *req_recv, int *send_count, int *recv_count, int up, int down, int back, int forward, int left, int right, MPI_Comm MCW, int nxt, int nyt, int nzt){

	int Xmax = PX;
	int Ymax = PY;
	int Zmax = PZ;
	if(coord[2] != Zmax - 1){
		MPI_Irecv(block_info->halo_Vux_down_recv, (nxt * nyt) * 2, MPI_BYTE, up, 3, MCW, &req_recv[(*recv_count)++]);
		MPI_Irecv(block_info->halo_Vuy_down_recv, (nxt * nyt) * 2, MPI_BYTE, up, 5, MCW, &req_recv[(*recv_count)++]);
	}
	
	//��寥��桃痍瞉嗆�中�函�瘚朱�箏��‘�桃痔�蝤賣耨��n���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[1] != 0){
		MPI_Irecv(block_info->halo_Vuy_front_top_recv, (nxt * nzt) * 2, MPI_BYTE, back, 9, MCW, &req_recv[(*recv_count)++]);
		MPI_Irecv(block_info->halo_Vwy_front_top_recv, (nxt * nzt) * 2, MPI_BYTE, back, 22, MCW, &req_recv[(*recv_count)++]);
	}
	//��寥��桃痍瞉嗆��典坐嚙???憯蕭??敶曄��?寡�ax���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[1] != Ymax - 1){
		MPI_Irecv(block_info->halo_Vux_back_top_recv, (nxt * nzt) * 2, MPI_BYTE, forward, 6, MCW, &req_recv[(*recv_count)++]);
		MPI_Irecv(block_info->halo_Vuz_back_top_recv, (nxt * nzt) * 2, MPI_BYTE, forward, 10, MCW, &req_recv[(*recv_count)++]);
	}
	//��寥��桃痍瞉嗆��抒盔嚙???憯蕭??敶曄��?寡�in���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[0] != 0){
		MPI_Irecv(block_info->halo_Vux_right_top_recv, (nyt * nzt) * 2, MPI_BYTE, left, 1, MCW, &req_recv[(*recv_count)++]);
		MPI_Irecv(block_info->halo_Vwx_right_top_recv, (nyt * nzt) * 2, MPI_BYTE, left, 21, MCW, &req_recv[(*recv_count)++]);
	}
	//��寥��桃痍瞉嗆��抒盔嚙???憯蕭??敶曄��?寡�ax���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[0] != Xmax - 1){
		MPI_Irecv(block_info->halo_Vuy_left_top_recv, (nyt * nzt) * 2, MPI_BYTE, right, 2, MCW, &req_recv[(*recv_count)++]);
		MPI_Irecv(block_info->halo_Vuz_left_top_recv, (nyt * nzt) * 2, MPI_BYTE, right, 4, MCW, &req_recv[(*recv_count)++]);
	}
}

void Send_halo_top_T(int myid, int *coord, blockInfo *block_info, MPI_Request *req_send, MPI_Request *req_recv, int *send_count, int *recv_count, int up, int down, int back, int forward, int left, int right, MPI_Comm MCW, int nxt, int nyt, int nzt){

	int Xmax = PX;
	int Ymax = PY;
	int Zmax = PZ;
	if(coord[2] != Zmax - 1){
		MPI_Isend(block_info->halo_Txz_up_pack, (nxt * nyt) * 2, MPI_BYTE, up, 19, MCW, &req_send[(*send_count)++]);
		MPI_Isend(block_info->halo_Tyz_up_pack, (nxt * nyt) * 2, MPI_BYTE, up, 20, MCW, &req_send[(*send_count)++]);
	}
	//��寥��桃痍瞉嗆�中�函�瘚朱�箏��‘�桃痔�蝤賣耨��n���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[1] != 0){

		MPI_Isend(block_info->halo_Tyy_back_top_pack, (nxt * nzt) * 2, MPI_BYTE, back, 15, MCW, &req_send[(*send_count)++]);
		MPI_Isend(block_info->halo_ss_back_top_pack, (nxt * nzt) * 2, MPI_BYTE, back, 25, MCW, &req_send[(*send_count)++]);
	}
	//��寥��桃痍瞉嗆��典坐嚙???憯蕭??敶曄��?寡�ax���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[1] != Ymax - 1){
		MPI_Isend(block_info->halo_Tyz_front_top_pack, (nxt * nzt) * 2, MPI_BYTE, forward, 16, MCW, &req_send[(*send_count)++]);
		MPI_Isend(block_info->halo_Txy_front_top_pack, (nxt * nzt) * 2, MPI_BYTE, forward, 17, MCW, &req_send[(*send_count)++]);
	}
	//��寥��桃痍瞉嗆��抒盔嚙???憯蕭??敶曄��?寡�in���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[0] != 0){
		MPI_Isend(block_info->halo_Txx_left_top_pack, (nyt * nzt) * 2, MPI_BYTE, left, 14, MCW, &req_send[(*send_count)++]);
		MPI_Isend(block_info->halo_ss_left_top_pack, (nyt * nzt) * 2, MPI_BYTE, left, 24, MCW, &req_send[(*send_count)++]);
	}
	//��寥��桃痍瞉嗆��抒盔嚙???憯蕭??敶曄��?寡�ax���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[0] != Xmax - 1){
		MPI_Isend(block_info->halo_Txy_right_top_pack, (nyt * nzt) * 2, MPI_BYTE, right, 12, MCW, &req_send[(*send_count)++]);
		MPI_Isend(block_info->halo_Txz_right_top_pack, (nyt * nzt) * 2, MPI_BYTE, right, 13, MCW, &req_send[(*send_count)++]);
	}
}

void Recv_halo_top_T(int myid, int *coord, blockInfo *block_info, MPI_Request *req_send, MPI_Request *req_recv, int *send_count, int *recv_count, int up, int down, int back, int forward, int left, int right, MPI_Comm MCW, int nxt, int nyt, int nzt){

	int Xmax = PX;
	int Ymax = PY;
	int Zmax = PZ;
	if(coord[2] != Zmax - 1){
		MPI_Irecv(block_info->halo_Tzz_down_recv, (nxt * nyt) * 2, MPI_BYTE, up, 18, MCW, &req_recv[(*recv_count)++]);
		MPI_Irecv(block_info->halo_ss_down_recv, (nxt * nyt) * 2, MPI_BYTE, up, 26, MCW, &req_recv[(*recv_count)++]);
	}
	//��寥��桃痍瞉嗆�中�函�瘚朱�箏��‘�桃痔�蝤賣耨��n���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[1] != 0){
		MPI_Irecv(block_info->halo_Tyz_front_top_recv, (nxt * nzt) * 2, MPI_BYTE, back, 16, MCW, &req_recv[(*recv_count)++]);
		MPI_Irecv(block_info->halo_Txy_front_top_recv, (nxt * nzt) * 2, MPI_BYTE, back, 17, MCW, &req_recv[(*recv_count)++]);
	}
	//��寥��桃痍瞉嗆��典坐嚙???憯蕭??敶曄��?寡�ax���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[1] != Ymax - 1){
		MPI_Irecv(block_info->halo_Tyy_back_top_recv, (nxt * nzt) * 2, MPI_BYTE, forward, 15, MCW, &req_recv[(*recv_count)++]);
		MPI_Irecv(block_info->halo_ss_back_top_recv, (nxt * nzt) * 2, MPI_BYTE, forward, 25, MCW, &req_recv[(*recv_count)++]);
	}
	//��寥��桃痍瞉嗆��抒盔嚙???憯蕭??敶曄��?寡�in���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[0] != 0){
		MPI_Irecv(block_info->halo_Txy_right_top_recv, (nyt * nzt) * 2, MPI_BYTE, left, 12, MCW, &req_recv[(*recv_count)++]);
		MPI_Irecv(block_info->halo_Txz_right_top_recv, (nyt * nzt) * 2, MPI_BYTE, left, 13, MCW, &req_recv[(*recv_count)++]);
	}
	//��寥��桃痍瞉嗆��抒盔嚙???憯蕭??敶曄��?寡�ax���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[0] != Xmax - 1){
		MPI_Irecv(block_info->halo_Txx_left_top_recv, (nyt * nzt) * 2, MPI_BYTE, right, 14, MCW, &req_recv[(*recv_count)++]);
		MPI_Irecv(block_info->halo_ss_left_top_recv, (nyt * nzt) * 2, MPI_BYTE, right, 24, MCW, &req_recv[(*recv_count)++]);
	}
}

void Send_halo_mid_V(int myid, int *coord, blockInfo *block_info, MPI_Request *req_send, MPI_Request *req_recv, int *send_count, int *recv_count, int up, int down, int back, int forward, int left, int right, MPI_Comm MCW, int nxt, int nyt, int nzt){
		
	int Xmax = PX;
	int Ymax = PY;
	int Zmax = PZ;
	//��寥��桃痍瞉嗆�中�函�瘚朱�箏��‘�桃痔�蝤賣耨��n���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[1] != 0){

		MPI_Isend(block_info->halo_Vux_back_mid_pack, (nxt * nzt) * 2, MPI_BYTE, back, 30, MCW, &req_send[(*send_count)++]);
		MPI_Isend(block_info->halo_Vuz_back_mid_pack, (nxt * nzt) * 2, MPI_BYTE, back, 31, MCW, &req_send[(*send_count)++]);
	}
	//��寥��桃痍瞉嗆��典坐嚙???憯蕭??敶曄��?寡�ax���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[1] != Ymax - 1){
		MPI_Isend(block_info->halo_Vuy_front_mid_pack, (nxt * nzt) * 2, MPI_BYTE, forward, 32, MCW, &req_send[(*send_count)++]);
		MPI_Isend(block_info->halo_Vwy_front_mid_pack, (nxt * nzt) * 2, MPI_BYTE, forward, 33, MCW, &req_send[(*send_count)++]);
	}
	//��寥��桃痍瞉嗆��抒盔嚙???憯蕭??敶曄��?寡�in���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[0] != 0){
		MPI_Isend(block_info->halo_Vuy_left_mid_pack, (nyt * nzt) * 2, MPI_BYTE, left, 34, MCW, &req_send[(*send_count)++]);
		MPI_Isend(block_info->halo_Vuz_left_mid_pack, (nyt * nzt) * 2, MPI_BYTE, left, 35, MCW, &req_send[(*send_count)++]);
	}
	//��寥��桃痍瞉嗆��抒盔嚙???憯蕭??敶曄��?寡�ax���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[0] != Xmax - 1){
		MPI_Isend(block_info->halo_Vux_right_mid_pack, (nyt * nzt) * 2, MPI_BYTE, right, 36, MCW, &req_send[(*send_count)++]);
		MPI_Isend(block_info->halo_Vwx_right_mid_pack, (nyt * nzt) * 2, MPI_BYTE, right, 37, MCW, &req_send[(*send_count)++]);
	}
}

void Recv_halo_mid_V(int myid, int *coord, blockInfo *block_info, MPI_Request *req_send, MPI_Request *req_recv, int *send_count, int *recv_count, int up, int down, int back, int forward, int left, int right, MPI_Comm MCW, int nxt, int nyt, int nzt){
		
	int Xmax = PX;
	int Ymax = PY;
	int Zmax = PZ;
	//��寥��桃痍瞉嗆�中�函�瘚朱�箏��‘�桃痔�蝤賣耨��n���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[1] != 0){
		MPI_Irecv(block_info->halo_Vuy_front_mid_recv, (nxt * nzt) * 2, MPI_BYTE, back, 32, MCW, &req_recv[(*recv_count)++]);
		MPI_Irecv(block_info->halo_Vwy_front_mid_recv, (nxt * nzt) * 2, MPI_BYTE, back, 33, MCW, &req_recv[(*recv_count)++]);
	}
	//��寥��桃痍瞉嗆��典坐嚙???憯蕭??敶曄��?寡�ax���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[1] != Ymax - 1){
		MPI_Irecv(block_info->halo_Vux_back_mid_recv, (nxt * nzt) * 2, MPI_BYTE, forward, 30, MCW, &req_recv[(*recv_count)++]);
		MPI_Irecv(block_info->halo_Vuz_back_mid_recv, (nxt * nzt) * 2, MPI_BYTE, forward, 31, MCW, &req_recv[(*recv_count)++]);
	}
	//��寥��桃痍瞉嗆��抒盔嚙???憯蕭??敶曄��?寡�in���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[0] != 0){
		MPI_Irecv(block_info->halo_Vux_right_mid_recv, (nyt * nzt) * 2, MPI_BYTE, left, 36, MCW, &req_recv[(*recv_count)++]);
		MPI_Irecv(block_info->halo_Vwx_right_mid_recv, (nyt * nzt) * 2, MPI_BYTE, left, 37, MCW, &req_recv[(*recv_count)++]);
	}
	//��寥��桃痍瞉嗆��抒盔嚙???憯蕭??敶曄��?寡�ax���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[0] != Xmax - 1){
		MPI_Irecv(block_info->halo_Vuy_left_mid_recv, (nyt * nzt) * 2, MPI_BYTE, right, 34, MCW, &req_recv[(*recv_count)++]);
		MPI_Irecv(block_info->halo_Vuz_left_mid_recv, (nyt * nzt) * 2, MPI_BYTE, right, 35, MCW, &req_recv[(*recv_count)++]);
	}
}

void Send_halo_mid_T(int myid, int *coord, blockInfo *block_info, MPI_Request *req_send, MPI_Request *req_recv, int *send_count, int *recv_count, int up, int down, int back, int forward, int left, int right, MPI_Comm MCW, int nxt, int nyt, int nzt){
		
	int Xmax = PX;
	int Ymax = PY;
	int Zmax = PZ;
	//��寥��桃痍瞉嗆�中�函�瘚朱�箏��‘�桃痔�蝤賣耨��n���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[1] != 0){

		MPI_Isend(block_info->halo_Tyy_back_mid_pack, (nxt * nzt) * 2, MPI_BYTE, back, 50, MCW, &req_send[(*send_count)++]);
		MPI_Isend(block_info->halo_ss_back_mid_pack, (nxt * nzt) * 2, MPI_BYTE, back, 51, MCW, &req_send[(*send_count)++]);
	}
	//��寥��桃痍瞉嗆��典坐嚙???憯蕭??敶曄��?寡�ax���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[1] != Ymax - 1){
		MPI_Isend(block_info->halo_Tyz_front_mid_pack, (nxt * nzt) * 2, MPI_BYTE, forward, 52, MCW, &req_send[(*send_count)++]);
		MPI_Isend(block_info->halo_Txy_front_mid_pack, (nxt * nzt) * 2, MPI_BYTE, forward, 53, MCW, &req_send[(*send_count)++]);
	}
	//��寥��桃痍瞉嗆��抒盔嚙???憯蕭??敶曄��?寡�in���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[0] != 0){
		MPI_Isend(block_info->halo_Txx_left_mid_pack, (nyt * nzt) * 2, MPI_BYTE, left, 54, MCW, &req_send[(*send_count)++]);
		MPI_Isend(block_info->halo_ss_left_mid_pack, (nyt * nzt) * 2, MPI_BYTE, left, 55, MCW, &req_send[(*send_count)++]);
	}
	//��寥��桃痍瞉嗆��抒盔嚙???憯蕭??敶曄��?寡�ax���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[0] != Xmax - 1){
		MPI_Isend(block_info->halo_Txy_right_mid_pack, (nyt * nzt) * 2, MPI_BYTE, right, 56, MCW, &req_send[(*send_count)++]);
		MPI_Isend(block_info->halo_Txz_right_mid_pack, (nyt * nzt) * 2, MPI_BYTE, right, 57, MCW, &req_send[(*send_count)++]);
	}
}

void Recv_halo_mid_T(int myid, int *coord, blockInfo *block_info, MPI_Request *req_send, MPI_Request *req_recv, int *send_count, int *recv_count, int up, int down, int back, int forward, int left, int right, MPI_Comm MCW, int nxt, int nyt, int nzt){
		
	int Xmax = PX;
	int Ymax = PY;
	int Zmax = PZ;
	//��寥��桃痍瞉嗆�中�函�瘚朱�箏��‘�桃痔�蝤賣耨��n���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[1] != 0){
		MPI_Irecv(block_info->halo_Tyz_front_mid_recv, (nxt * nzt) * 2, MPI_BYTE, back, 52, MCW, &req_recv[(*recv_count)++]);
		MPI_Irecv(block_info->halo_Txy_front_mid_recv, (nxt * nzt) * 2, MPI_BYTE, back, 53, MCW, &req_recv[(*recv_count)++]);
	}
	//��寥��桃痍瞉嗆��典坐嚙???憯蕭??敶曄��?寡�ax���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[1] != Ymax - 1){
		MPI_Irecv(block_info->halo_Tyy_back_mid_recv, (nxt * nzt) * 2, MPI_BYTE, forward, 50, MCW, &req_recv[(*recv_count)++]);
		MPI_Irecv(block_info->halo_ss_back_mid_recv, (nxt * nzt) * 2, MPI_BYTE, forward, 51, MCW, &req_recv[(*recv_count)++]);
	}
	//��寥��桃痍瞉嗆��抒盔嚙???憯蕭??敶曄��?寡�in���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[0] != 0){
		MPI_Irecv(block_info->halo_Txy_right_mid_recv, (nyt * nzt) * 2, MPI_BYTE, left, 56, MCW, &req_recv[(*recv_count)++]);
		MPI_Irecv(block_info->halo_Txz_right_mid_recv, (nyt * nzt) * 2, MPI_BYTE, left, 57, MCW, &req_recv[(*recv_count)++]);
	}
	//��寥��桃痍瞉嗆��抒盔嚙???憯蕭??敶曄��?寡�ax���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[0] != Xmax - 1){
		MPI_Irecv(block_info->halo_Txx_left_mid_recv, (nyt * nzt) * 2, MPI_BYTE, right, 54, MCW, &req_recv[(*recv_count)++]);
		MPI_Irecv(block_info->halo_ss_left_mid_recv, (nyt * nzt) * 2, MPI_BYTE, right, 55, MCW, &req_recv[(*recv_count)++]);
	}
}

void Send_halo_bottom_V(int myid, int *coord, blockInfo *block_info, MPI_Request *req_send, MPI_Request *req_recv, int *send_count, int *recv_count, int up, int down, int back, int forward, int left, int right, MPI_Comm MCW, int nxt, int nyt, int nzt){

	int Xmax = PX;
	int Ymax = PY;
	int Zmax = PZ;
	//��寥��桃痍瞉嗆��批�嚙???�祆��瘚那���瞈�喲�桀�憿?蝻螂?嚙???
	if(coord[2] != 0){
		MPI_Isend(block_info->halo_Vux_down_pack, (nxt * nyt) * 2, MPI_BYTE, down, 3, MCW, &req_send[(*send_count)++]);
		MPI_Isend(block_info->halo_Vuy_down_pack, (nxt * nyt) * 2, MPI_BYTE, down, 5, MCW, &req_send[(*send_count)++]);
	}
		//��寥��桃痍瞉嗆�中�函�瘚朱�箏��‘�桃痔�蝤賣耨��n���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[1] != 0){

		MPI_Isend(block_info->halo_Vux_back_bottom_pack, (nxt * nzt) * 2, MPI_BYTE, back, 40, MCW, &req_send[(*send_count)++]);
		MPI_Isend(block_info->halo_Vuz_back_bottom_pack, (nxt * nzt) * 2, MPI_BYTE, back, 41, MCW, &req_send[(*send_count)++]);
	}
	//��寥��桃痍瞉嗆��典坐嚙???憯蕭??敶曄��?寡�ax���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[1] != Ymax - 1){
		MPI_Isend(block_info->halo_Vuy_front_bottom_pack, (nxt * nzt) * 2, MPI_BYTE, forward, 42, MCW, &req_send[(*send_count)++]);
		MPI_Isend(block_info->halo_Vwy_front_bottom_pack, (nxt * nzt) * 2, MPI_BYTE, forward, 43, MCW, &req_send[(*send_count)++]);
	}
	//��寥��桃痍瞉嗆��抒盔嚙???憯蕭??敶曄��?寡�in���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[0] != 0){
		MPI_Isend(block_info->halo_Vuy_left_bottom_pack, (nyt * nzt) * 2, MPI_BYTE, left, 44, MCW, &req_send[(*send_count)++]);
		MPI_Isend(block_info->halo_Vuz_left_bottom_pack, (nyt * nzt) * 2, MPI_BYTE, left, 45, MCW, &req_send[(*send_count)++]);
	}
	//��寥��桃痍瞉嗆��抒盔嚙???憯蕭??敶曄��?寡�ax���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[0] != Xmax - 1){
		MPI_Isend(block_info->halo_Vux_right_bottom_pack, (nyt * nzt) * 2, MPI_BYTE, right, 46, MCW, &req_send[(*send_count)++]);
		MPI_Isend(block_info->halo_Vwx_right_bottom_pack, (nyt * nzt) * 2, MPI_BYTE, right, 47, MCW, &req_send[(*send_count)++]);
	}
	
	
}

void Recv_halo_bottom_V(int myid, int *coord, blockInfo *block_info, MPI_Request *req_send, MPI_Request *req_recv, int *send_count, int *recv_count, int up, int down, int back, int forward, int left, int right, MPI_Comm MCW, int nxt, int nyt, int nzt){

	int Xmax = PX;
	int Ymax = PY;
	int Zmax = PZ;
	//��寥��桃痍瞉嗆��批�嚙???�祆��瘚那���瞈�喲�桀�憿?蝻螂?嚙???
	if(coord[2] != 0){
		MPI_Irecv(block_info->halo_Vuz_up_recv, (nxt * nyt) * 2, MPI_BYTE, down, 7, MCW, &req_recv[(*recv_count)++]);
		MPI_Irecv(block_info->halo_Vwz_up_recv, (nxt * nyt) * 2, MPI_BYTE, down, 23, MCW, &req_recv[(*recv_count)++]);
	}
		//��寥��桃痍瞉嗆�中�函�瘚朱�箏��‘�桃痔�蝤賣耨��n���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[1] != 0){
		MPI_Irecv(block_info->halo_Vuy_front_bottom_recv, (nxt * nzt) * 2, MPI_BYTE, back, 42, MCW, &req_recv[(*recv_count)++]);
		MPI_Irecv(block_info->halo_Vwy_front_bottom_recv, (nxt * nzt) * 2, MPI_BYTE, back, 43, MCW, &req_recv[(*recv_count)++]);
	}
	//��寥��桃痍瞉嗆��典坐嚙???憯蕭??敶曄��?寡�ax���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[1] != Ymax - 1){
		MPI_Irecv(block_info->halo_Vux_back_bottom_recv, (nxt * nzt) * 2, MPI_BYTE, forward, 40, MCW, &req_recv[(*recv_count)++]);
		MPI_Irecv(block_info->halo_Vuz_back_bottom_recv, (nxt * nzt) * 2, MPI_BYTE, forward, 41, MCW, &req_recv[(*recv_count)++]);
	}
	//��寥��桃痍瞉嗆��抒盔嚙???憯蕭??敶曄��?寡�in���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[0] != 0){
		MPI_Irecv(block_info->halo_Vux_right_bottom_recv, (nyt * nzt) * 2, MPI_BYTE, left, 46, MCW, &req_recv[(*recv_count)++]);
		MPI_Irecv(block_info->halo_Vwx_right_bottom_recv, (nyt * nzt) * 2, MPI_BYTE, left, 47, MCW, &req_recv[(*recv_count)++]);
	}
	//��寥��桃痍瞉嗆��抒盔嚙???憯蕭??敶曄��?寡�ax���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[0] != Xmax - 1){
		MPI_Irecv(block_info->halo_Vuy_left_bottom_recv, (nyt * nzt) * 2, MPI_BYTE, right, 44, MCW, &req_recv[(*recv_count)++]);
		MPI_Irecv(block_info->halo_Vuz_left_bottom_recv, (nyt * nzt) * 2, MPI_BYTE, right, 45, MCW, &req_recv[(*recv_count)++]);
	}
	
	
}

void Send_halo_bottom_T(int myid, int *coord, blockInfo *block_info, MPI_Request *req_send, MPI_Request *req_recv, int *send_count, int *recv_count, int up, int down, int back, int forward, int left, int right, MPI_Comm MCW, int nxt, int nyt, int nzt){

	int Xmax = PX;
	int Ymax = PY;
	int Zmax = PZ;
	//��寥��桃痍瞉嗆��批�嚙???�祆��瘚那���瞈�喲�桀�憿?蝻螂?嚙???
	if(coord[2] != 0){
		MPI_Isend(block_info->halo_Tzz_down_pack, (nxt * nyt) * 2, MPI_BYTE, down, 18, MCW, &req_send[(*send_count)++]);
		MPI_Isend(block_info->halo_ss_down_pack, (nxt * nyt) * 2, MPI_BYTE, down, 26, MCW, &req_send[(*send_count)++]);
	}
	//��寥��桃痍瞉嗆�中�函�瘚朱�箏��‘�桃痔�蝤賣耨��n���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[1] != 0){

		MPI_Isend(block_info->halo_Tyy_back_bottom_pack, (nxt * nzt) * 2, MPI_BYTE, back, 60, MCW, &req_send[(*send_count)++]);
		MPI_Isend(block_info->halo_ss_back_bottom_pack, (nxt * nzt) * 2, MPI_BYTE, back, 61, MCW, &req_send[(*send_count)++]);
	}
	//��寥��桃痍瞉嗆��典坐嚙???憯蕭??敶曄��?寡�ax���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[1] != Ymax - 1){
		MPI_Isend(block_info->halo_Tyz_front_bottom_pack, (nxt * nzt) * 2, MPI_BYTE, forward, 62, MCW, &req_send[(*send_count)++]);
		MPI_Isend(block_info->halo_Txy_front_bottom_pack, (nxt * nzt) * 2, MPI_BYTE, forward, 63, MCW, &req_send[(*send_count)++]);
	}
	//��寥��桃痍瞉嗆��抒盔嚙???憯蕭??敶曄��?寡�in���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[0] != 0){
		MPI_Isend(block_info->halo_Txx_left_bottom_pack, (nyt * nzt) * 2, MPI_BYTE, left, 64, MCW, &req_send[(*send_count)++]);
		MPI_Isend(block_info->halo_ss_left_bottom_pack, (nyt * nzt) * 2, MPI_BYTE, left, 65, MCW, &req_send[(*send_count)++]);
	}
	//��寥��桃痍瞉嗆��抒盔嚙???憯蕭??敶曄��?寡�ax���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[0] != Xmax - 1){
		MPI_Isend(block_info->halo_Txy_right_bottom_pack, (nyt * nzt) * 2, MPI_BYTE, right, 66, MCW, &req_send[(*send_count)++]);
		MPI_Isend(block_info->halo_Txz_right_bottom_pack, (nyt * nzt) * 2, MPI_BYTE, right, 67, MCW, &req_send[(*send_count)++]);
	}
	
	
}

void Recv_halo_bottom_T(int myid, int *coord, blockInfo *block_info, MPI_Request *req_send, MPI_Request *req_recv, int *send_count, int *recv_count, int up, int down, int back, int forward, int left, int right, MPI_Comm MCW, int nxt, int nyt, int nzt){

	int Xmax = PX;
	int Ymax = PY;
	int Zmax = PZ;
	//��寥��桃痍瞉嗆��批�嚙???�祆��瘚那���瞈�喲�桀�憿?蝻螂?嚙???
	if(coord[2] != 0){
		MPI_Irecv(block_info->halo_Txz_up_recv, (nxt * nyt) * 2, MPI_BYTE, down, 19, MCW, &req_recv[(*recv_count)++]);
		MPI_Irecv(block_info->halo_Tyz_up_recv, (nxt * nyt) * 2, MPI_BYTE, down, 20, MCW, &req_recv[(*recv_count)++]);
	}
	//��寥��桃痍瞉嗆�中�函�瘚朱�箏��‘�桃痔�蝤賣耨��n���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[1] != 0){
		MPI_Irecv(block_info->halo_Tyz_front_bottom_recv, (nxt * nzt) * 2, MPI_BYTE, back, 62, MCW, &req_recv[(*recv_count)++]);
		MPI_Irecv(block_info->halo_Txy_front_bottom_recv, (nxt * nzt) * 2, MPI_BYTE, back, 63, MCW, &req_recv[(*recv_count)++]);
	}
	//��寥��桃痍瞉嗆��典坐嚙???憯蕭??敶曄��?寡�ax���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[1] != Ymax - 1){
		MPI_Irecv(block_info->halo_Tyy_back_bottom_recv, (nxt * nzt) * 2, MPI_BYTE, forward, 60, MCW, &req_recv[(*recv_count)++]);
		MPI_Irecv(block_info->halo_ss_back_bottom_recv, (nxt * nzt) * 2, MPI_BYTE, forward, 61, MCW, &req_recv[(*recv_count)++]);
	}
	//��寥��桃痍瞉嗆��抒盔嚙???憯蕭??敶曄��?寡�in���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[0] != 0){
		MPI_Irecv(block_info->halo_Txy_right_bottom_recv, (nyt * nzt) * 2, MPI_BYTE, left, 66, MCW, &req_recv[(*recv_count)++]);
		MPI_Irecv(block_info->halo_Txz_right_bottom_recv, (nyt * nzt) * 2, MPI_BYTE, left, 67, MCW, &req_recv[(*recv_count)++]);
	}
	//��寥��桃痍瞉嗆��抒盔嚙???憯蕭??敶曄��?寡�ax���蕭??�Ｗ旬�拍��輻�嚙??
	if(coord[0] != Xmax - 1){
		MPI_Irecv(block_info->halo_Txx_left_bottom_recv, (nyt * nzt) * 2, MPI_BYTE, right, 64, MCW, &req_recv[(*recv_count)++]);
		MPI_Irecv(block_info->halo_ss_left_bottom_recv, (nyt * nzt) * 2, MPI_BYTE, right, 65, MCW, &req_recv[(*recv_count)++]);
	}
}
//-------------------------------------------------------------------------------------------------------------------------------
//wait data send and recive
struct HaloRequests {
	MPI_Request sends[MAX_REQUESTS], receives[MAX_REQUESTS];
	int send_count = 0, recv_count = 0;

	void wait() {
		MPI_Waitall(recv_count, receives, MPI_STATUSES_IGNORE);
		MPI_Waitall(send_count, sends, MPI_STATUSES_IGNORE);
		recv_count = send_count = 0;
	}
};

void Pack_haloVtop(int pid, int halo_part, int *coord, blockInfo *block_info, int nxt, int nyt, int nzt, cudaStream_t stream){
	
	dim3 Block;
	dim3 Grid;
	int Xmax = PX;
	int Ymax = PY;
	int Zmax = PZ;


	//���乒�屋尖憒斤��嚙???瘚澆���典�憡����單�蝻儘蝜祚�詨�憿蔥鈭�Ｘ�����乒y
	Block.x = 16;
	Block.y = 8;
	Block.z = 1;
	Grid.x = (grid::owned_x + Block.x - 1)/ Block.x;
	Grid.y = (grid::owned_y + Block.y - 1)/ Block.y;
	Grid.z = 1;

	//��寥��桃痍瞉嗆��抒府ax�箏����餃�����瞈∟�地lo 2  �餌蝺斤跼�Ｘ嚙???
	if(coord[2] != Zmax - 1 && halo_part == 2){
		gather_halo_xy <<< Grid, Block, 0, stream >>>(block_info->d_vuz, block_info->halo_Vuz_up_pack, grid::owned_z);  //tran
		gather_halo_xy <<< Grid, Block, 0, stream >>>(block_info->d_vwz, block_info->halo_Vwz_up_pack, grid::owned_z);
	}

	//���乒�屋屹憒斤��嚙???瘚澆���典�憡���姘
	Block.x = 16;
	Block.y = 1;
	Block.z = 8;
	Grid.x = (grid::owned_x + Block.x - 1)/ Block.x;
	Grid.y = 1;
	Grid.z = (grid::slab_depth + Block.z - 1)/ Block.z;
	//��寥��桃痍瞉嗆��Ｗ�min�箏����餃嚙???,���乒�恬飾撖桃�?憿蝷?嫘?憒����乒z憒斤��嚙???嚙???
	if(coord[1] != 0)
	{
		gather_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_vux, block_info->halo_Vux_back_top_pack, 1, halo_part);
		gather_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_vuz, block_info->halo_Vuz_back_top_pack, 1, halo_part);
	}
	//��寥��桃痍瞉嗆��Ｗ�max�箏����餃瞈��祇��游�芰����箸��喟摰��儭賬?�瘙�嚙???憒斤��嚙???嚙???
	if(coord[1] != Ymax - 1)
	{
		gather_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_vuy, block_info->halo_Vuy_front_top_pack, nyt, halo_part);
		gather_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_vwy, block_info->halo_Vwy_front_top_pack, nyt, halo_part);
	}

	//���乒�屋囫憒斤��嚙???瘚澆���典�憡���姘
	Block.x = 1;
	Block.y = 16;
	Block.z = 8;
	Grid.x = 1;
	Grid.y = (grid::owned_y + Block.y - 1)/ Block.y;
	Grid.z = (grid::slab_depth + Block.z - 1)/ Block.z;
	//��寥��桃痍瞉嗆�中�函�瘚�min���蕭??�Ｗ旬�拍���憓�憭�嚙???撠剝��恬飾撖桃�?憿憿��童�孵蝨���儒?憒斤��嚙???嚙???
	if(coord[0] != 0){
		gather_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_vuy, block_info->halo_Vuy_left_top_pack, 1, halo_part);
		gather_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_vuz, block_info->halo_Vuz_left_top_pack, 1, halo_part);
	}
	//��寥��桃痍瞉嗆�中�函�瘚�max���蕭??�Ｗ旬�拍���憓�憭�嚙???撠剝��恬飾撖桃�?憿���剖孚������乒z憒斤��嚙???嚙???
	if(coord[0] != Xmax - 1){
		gather_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_vux, block_info->halo_Vux_right_top_pack, nxt, halo_part);
		gather_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_vwx, block_info->halo_Vwx_right_top_pack, nxt, halo_part);
	}

}

void Pack_haloVmid(int pid, int halo_part, int *coord, blockInfo *block_info, int nxt, int nyt, int nzt, cudaStream_t stream){
	
	dim3 Block;
	dim3 Grid;
	int Xmax = PX;
	int Ymax = PY;
	int Zmax = PZ;

	//���乒�屋屹憒斤��嚙???瘚澆���典�憡���姘
	Block.x = 16;
	Block.y = 1;
	Block.z = 8;
	Grid.x = (grid::owned_x + Block.x - 1)/ Block.x;
	Grid.y = 1;
	Grid.z = (grid::slab_depth + Block.z - 1)/ Block.z;
	//��寥��桃痍瞉嗆��Ｗ�min�箏����餃嚙???,���乒�恬飾撖桃�?憿蝷?嫘?憒����乒z憒斤��嚙???嚙???
	if(coord[1] != 0)
	{
		gather_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_vux, block_info->halo_Vux_back_mid_pack, 1, halo_part);
		gather_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_vuz, block_info->halo_Vuz_back_mid_pack, 1, halo_part);
	}
	//��寥��桃痍瞉嗆��Ｗ�max�箏����餃瞈��祇��游�芰����箸��喟摰��儭賬?�瘙�嚙???憒斤��嚙???嚙???
	if(coord[1] != Ymax - 1)
	{
		gather_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_vuy, block_info->halo_Vuy_front_mid_pack, nyt, halo_part);
		gather_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_vwy, block_info->halo_Vwy_front_mid_pack, nyt, halo_part);
	}

	//���乒�屋囫憒斤��嚙???瘚澆���典�憡���姘
	Block.x = 1;
	Block.y = 16;
	Block.z = 8;
	Grid.x = 1;
	Grid.y = (grid::owned_y + Block.y - 1)/ Block.y;
	Grid.z = (grid::slab_depth + Block.z - 1)/ Block.z;
	//��寥��桃痍瞉嗆�中�函�瘚�min���蕭??�Ｗ旬�拍���憓�憭�嚙???撠剝��恬飾撖桃�?憿憿��童�孵蝨���儒?憒斤��嚙???嚙???
	if(coord[0] != 0){
		gather_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_vuy, block_info->halo_Vuy_left_mid_pack, 1, halo_part);
		gather_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_vuz, block_info->halo_Vuz_left_mid_pack, 1, halo_part);
	}
	//��寥��桃痍瞉嗆�中�函�瘚�max���蕭??�Ｗ旬�拍���憓�憭�嚙???撠剝��恬飾撖桃�?憿���剖孚������乒z憒斤��嚙???嚙???
	if(coord[0] != Xmax - 1){
		gather_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_vux, block_info->halo_Vux_right_mid_pack, nxt, halo_part);
		gather_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_vwx, block_info->halo_Vwx_right_mid_pack, nxt, halo_part);
	}
}

void Pack_haloVbottom(int pid, int halo_part, int *coord, blockInfo *block_info, int nxt, int nyt, int nzt, cudaStream_t stream){
	
	dim3 Block;
	dim3 Grid;
	int Xmax = PX;
	int Ymax = PY;
	int Zmax = PZ;
	

	//���乒�屋屹憒斤��嚙???瘚澆���典�憡���姘
	Block.x = 16;
	Block.y = 1;
	Block.z = 8;
	Grid.x = (grid::owned_x + Block.x - 1)/ Block.x;
	Grid.y = 1;
	Grid.z = (grid::slab_depth + Block.z - 1)/ Block.z;
	//��寥��桃痍瞉嗆��Ｗ�min�箏����餃嚙???,���乒�恬飾撖桃�?憿蝷?嫘?憒����乒z憒斤��嚙???嚙???
	if(coord[1] != 0)
	{
		gather_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_vux, block_info->halo_Vux_back_bottom_pack, 1, halo_part);
		gather_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_vuz, block_info->halo_Vuz_back_bottom_pack, 1, halo_part);
	}
	//��寥��桃痍瞉嗆��Ｗ�max�箏����餃瞈��祇��游�芰����箸��喟摰��儭賬?�瘙�嚙???憒斤��嚙???嚙???
	if(coord[1] != Ymax - 1)
	{
		gather_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_vuy, block_info->halo_Vuy_front_bottom_pack, nyt, halo_part);
		gather_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_vwy, block_info->halo_Vwy_front_bottom_pack, nyt, halo_part);
	}

	//���乒�屋囫憒斤��嚙???瘚澆���典�憡���姘
	Block.x = 1;
	Block.y = 16;
	Block.z = 8;
	Grid.x = 1;
	Grid.y = (grid::owned_y + Block.y - 1)/ Block.y;
	Grid.z = (grid::slab_depth + Block.z - 1)/ Block.z;
	//��寥��桃痍瞉嗆�中�函�瘚�min���蕭??�Ｗ旬�拍���憓�憭�嚙???撠剝��恬飾撖桃�?憿憿��童�孵蝨���儒?憒斤��嚙???嚙???
	if(coord[0] != 0){
		gather_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_vuy, block_info->halo_Vuy_left_bottom_pack, 1, halo_part);
		gather_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_vuz, block_info->halo_Vuz_left_bottom_pack, 1, halo_part);
	}
	//��寥��桃痍瞉嗆�中�函�瘚�max���蕭??�Ｗ旬�拍���憓�憭�嚙???撠剝��恬飾撖桃�?憿���剖孚������乒z憒斤��嚙???嚙???
	if(coord[0] != Xmax - 1){
		gather_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_vux, block_info->halo_Vux_right_bottom_pack, nxt, halo_part);
		gather_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_vwx, block_info->halo_Vwx_right_bottom_pack, nxt, halo_part);
	}
	
	//���乒�屋尖憒斤��嚙???瘚澆���典�憡����單�蝻儘蝜祚�詨�憿蝶��嚚�嚙???
	Block.x = 16;
	Block.y = 8;
	Block.z = 1;
	Grid.x = (grid::owned_x + Block.x - 1)/ Block.x;
	Grid.y = (grid::owned_y + Block.y - 1)/ Block.y;
	Grid.z = 1;
	if(coord[2] != 0 && halo_part == 0){	
		gather_halo_xy <<< Grid, Block, 0, stream >>>(block_info->d_vux, block_info->halo_Vux_down_pack, 1);
		gather_halo_xy <<< Grid, Block, 0, stream >>>(block_info->d_vuy, block_info->halo_Vuy_down_pack, 1);
	}

}

void Pack_haloTtop(int pid, int halo_part, int *coord, blockInfo *block_info, int nxt, int nyt, int nzt, cudaStream_t stream){
	
	dim3 Block;
	dim3 Grid;
	int Xmax = PX;
	int Ymax = PY;
	int Zmax = PZ;

	//���乒�屋尖憒斤��嚙???瘚澆���典�憡����單�蝻儘蝜祚�詨�憿蔥鈭�Ｘ�����乒y
	Block.x = 16;
	Block.y = 8;
	Block.z = 1;
	Grid.x = (grid::owned_x + Block.x - 1)/ Block.x;
	Grid.y = (grid::owned_y + Block.y - 1)/ Block.y;
	Grid.z = 1;


	//��寥��桃痍瞉嗆��抒府ax�箏����餃�����瞈∟�地lo 0  �餌蝺斤跼�Ｘ嚙???
	if(coord[2] != Zmax - 1 && halo_part == 2){
		gather_halo_xy <<< Grid, Block, 0, stream >>>(block_info->d_txz, block_info->halo_Txz_up_pack, grid::owned_z);  //tran
		gather_halo_xy <<< Grid, Block, 0, stream >>>(block_info->d_tyz, block_info->halo_Tyz_up_pack, grid::owned_z);
	}

	//���乒�屋屹憒斤��嚙???瘚澆���典�憡���姘
	Block.x = 16;
	Block.y = 1;
	Block.z = 8;
	Grid.x = (grid::owned_x + Block.x - 1)/ Block.x;
	Grid.y = 1;
	Grid.z = (grid::slab_depth + Block.z - 1)/ Block.z;
	//��寥��桃痍瞉嗆��Ｗ�min�箏����餃嚙???,���乒�恬飾撖桃�?憿蝷?嫘?憒����乒z憒斤��嚙???嚙???
	if(coord[1] != 0)
	{
		gather_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_tyy, block_info->halo_Tyy_back_top_pack, 1, halo_part);
		gather_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_ss, block_info->halo_ss_back_top_pack, 1, halo_part);
	}
	//��寥��桃痍瞉嗆��Ｗ�max�箏����餃瞈��祇��游�芰����箸��喟摰��儭賬?�瘙�嚙???憒斤��嚙???嚙???
	if(coord[1] != Ymax - 1)
	{
		gather_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_tyz, block_info->halo_Tyz_front_top_pack, nyt, halo_part);
		gather_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_txy, block_info->halo_Txy_front_top_pack, nyt, halo_part);
	}

	//���乒�屋囫憒斤��嚙???瘚澆���典�憡���姘
	Block.x = 1;
	Block.y = 16;
	Block.z = 8;
	Grid.x = 1;
	Grid.y = (grid::owned_y + Block.y - 1)/ Block.y;
	Grid.z = (grid::slab_depth + Block.z - 1)/ Block.z;
	//��寥��桃痍瞉嗆�中�函�瘚�min���蕭??�Ｗ旬�拍���憓�憭�嚙???撠剝��恬飾撖桃�?憿憿��童�孵蝨���儒?憒斤��嚙???嚙???
	if(coord[0] != 0){
		gather_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_txx, block_info->halo_Txx_left_top_pack, 1, halo_part);
		gather_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_ss, block_info->halo_ss_left_top_pack, 1, halo_part);
	}
	//��寥��桃痍瞉嗆�中�函�瘚�max���蕭??�Ｗ旬�拍���憓�憭�嚙???撠剝��恬飾撖桃�?憿���剖孚������乒z憒斤��嚙???嚙???
	if(coord[0] != Xmax - 1){
		gather_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_txy, block_info->halo_Txy_right_top_pack, nxt, halo_part);
		gather_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_txz, block_info->halo_Txz_right_top_pack, nxt, halo_part);
	}

}

void Pack_haloTmid(int pid, int halo_part, int *coord, blockInfo *block_info, int nxt, int nyt, int nzt, cudaStream_t stream){
	
	dim3 Block;
	dim3 Grid;
	int Xmax = PX;
	int Ymax = PY;
	int Zmax = PZ;

	//���乒�屋屹憒斤��嚙???瘚澆���典�憡���姘
	Block.x = 16;
	Block.y = 1;
	Block.z = 8;
	Grid.x = (grid::owned_x + Block.x - 1)/ Block.x;
	Grid.y = 1;
	Grid.z = (grid::slab_depth + Block.z - 1)/ Block.z;
	//��寥��桃痍瞉嗆��Ｗ�min�箏����餃嚙???,���乒�恬飾撖桃�?憿蝷?嫘?憒����乒z憒斤��嚙???嚙???
	if(coord[1] != 0)
	{
		gather_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_tyy, block_info->halo_Tyy_back_mid_pack, 1, halo_part);
		gather_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_ss, block_info->halo_ss_back_mid_pack, 1, halo_part);
	}
	//��寥��桃痍瞉嗆��Ｗ�max�箏����餃瞈��祇��游�芰����箸��喟摰��儭賬?�瘙�嚙???憒斤��嚙???嚙???
	if(coord[1] != Ymax - 1)
	{
		gather_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_tyz, block_info->halo_Tyz_front_mid_pack, nyt, halo_part);
		gather_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_txy, block_info->halo_Txy_front_mid_pack, nyt, halo_part);
	}

	//���乒�屋囫憒斤��嚙???瘚澆���典�憡���姘
	Block.x = 1;
	Block.y = 16;
	Block.z = 8;
	Grid.x = 1;
	Grid.y = (grid::owned_y + Block.y - 1)/ Block.y;
	Grid.z = (grid::slab_depth + Block.z - 1)/ Block.z;
	//��寥��桃痍瞉嗆�中�函�瘚�min���蕭??�Ｗ旬�拍���憓�憭�嚙???撠剝��恬飾撖桃�?憿憿��童�孵蝨���儒?憒斤��嚙???嚙???
	if(coord[0] != 0){
		gather_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_txx, block_info->halo_Txx_left_mid_pack, 1, halo_part);
		gather_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_ss, block_info->halo_ss_left_mid_pack, 1, halo_part);
	}
	//��寥��桃痍瞉嗆�中�函�瘚�max���蕭??�Ｗ旬�拍���憓�憭�嚙???撠剝��恬飾撖桃�?憿���剖孚������乒z憒斤��嚙???嚙???
	if(coord[0] != Xmax - 1){
		gather_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_txy, block_info->halo_Txy_right_mid_pack, nxt, halo_part);
		gather_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_txz, block_info->halo_Txz_right_mid_pack, nxt, halo_part);
	}
	
}

void Pack_haloTbottom(int pid, int halo_part, int *coord, blockInfo *block_info, int nxt, int nyt, int nzt, cudaStream_t stream){
	
	dim3 Block;
	dim3 Grid;
	int Xmax = PX;
	int Ymax = PY;
	int Zmax = PZ;

	//���乒�屋屹憒斤��嚙???瘚澆���典�憡���姘
	Block.x = 16;
	Block.y = 1;
	Block.z = 8;
	Grid.x = (grid::owned_x + Block.x - 1)/ Block.x;
	Grid.y = 1;
	Grid.z = (grid::slab_depth + Block.z - 1)/ Block.z;
	//��寥��桃痍瞉嗆��Ｗ�min�箏����餃嚙???,���乒�恬飾撖桃�?憿蝷?嫘?憒����乒z憒斤��嚙???嚙???
	if(coord[1] != 0)
	{
		gather_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_tyy, block_info->halo_Tyy_back_bottom_pack, 1, halo_part);
		gather_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_ss, block_info->halo_ss_back_bottom_pack, 1, halo_part);
	}
	//��寥��桃痍瞉嗆��Ｗ�max�箏����餃瞈��祇��游�芰����箸��喟摰��儭賬?�瘙�嚙???憒斤��嚙???嚙???
	if(coord[1] != Ymax - 1)
	{
		gather_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_tyz, block_info->halo_Tyz_front_bottom_pack, nyt, halo_part);
		gather_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_txy, block_info->halo_Txy_front_bottom_pack, nyt, halo_part);
	}

	//���乒�屋囫憒斤��嚙???瘚澆���典�憡���姘
	Block.x = 1;
	Block.y = 16;
	Block.z = 8;
	Grid.x = 1;
	Grid.y = (grid::owned_y + Block.y - 1)/ Block.y;
	Grid.z = (grid::slab_depth + Block.z - 1)/ Block.z;
	//��寥��桃痍瞉嗆�中�函�瘚�min���蕭??�Ｗ旬�拍���憓�憭�嚙???撠剝��恬飾撖桃�?憿憿��童�孵蝨���儒?憒斤��嚙???嚙???
	if(coord[0] != 0){
		gather_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_txx, block_info->halo_Txx_left_bottom_pack, 1, halo_part);
		gather_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_ss, block_info->halo_ss_left_bottom_pack, 1, halo_part);
	}
	//��寥��桃痍瞉嗆�中�函�瘚�max���蕭??�Ｗ旬�拍���憓�憭�嚙???撠剝��恬飾撖桃�?憿���剖孚������乒z憒斤��嚙???嚙???
	if(coord[0] != Xmax - 1){
		gather_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_txy, block_info->halo_Txy_right_bottom_pack, nxt, halo_part);
		gather_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_txz, block_info->halo_Txz_right_bottom_pack, nxt, halo_part);
	}
	
	//���乒�屋尖憒斤��嚙???瘚澆���典�憡����單�蝻儘蝜祚�詨�憿蝶��嚚�嚙???
	Block.x = 16;
	Block.y = 8;
	Block.z = 1;
	Grid.x = (grid::owned_x + Block.x - 1)/ Block.x;
	Grid.y = (grid::owned_y + Block.y - 1)/ Block.y;
	Grid.z = 1;
	if(coord[2] != 0 && halo_part == 0){	
		gather_halo_xy <<< Grid, Block, 0, stream >>>(block_info->d_tzz, block_info->halo_Tzz_down_pack, 1);
		gather_halo_xy <<< Grid, Block, 0, stream >>>(block_info->d_ss, block_info->halo_ss_down_pack, 1);
	}

}

void Unpack_haloVtop(int halo_part, int *coord, blockInfo *block_info, int nxt, int nyt, int nzt, cudaStream_t stream){
	
	dim3 Block;
	dim3 Grid;
	int Xmax = PX;
	int Ymax = PY;
	int Zmax = PZ;


	Block.x = 16;
	Block.y = 8;
	Block.z = 1;
	Grid.x = (grid::owned_x + Block.x - 1)/ Block.x;
	Grid.y = (grid::owned_y + Block.y - 1)/ Block.y;
	Grid.z = 1;

	//��寥��桃痍瞉嗆��抒府ax�箏����餃�����瞈∟�地lo 0  �餌蝺斤跼�Ｘ嚙???
	if(coord[2] != Zmax - 1 && halo_part == 2){	
		scatter_halo_xy<<< Grid, Block, 0, stream >>>(block_info->d_vux, block_info->halo_Vux_down_recv, grid::owned_z + 1);
		scatter_halo_xy<<< Grid, Block, 0, stream >>>(block_info->d_vuy, block_info->halo_Vuy_down_recv, grid::owned_z + 1);
	}

	Block.x = 16;
	Block.y = 1;
	Block.z = 8;
	Grid.x = (grid::owned_x + Block.x - 1)/ Block.x;
	Grid.y = 1;
	Grid.z = (grid::slab_depth + Block.z - 1)/ Block.z;
	//��寥��桃痍瞉嗆��Ｗ�min�箏����餃嚙???
	if(coord[1] != 0)
	{
		scatter_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_vuy, block_info->halo_Vuy_front_top_recv, 0, halo_part);
		scatter_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_vwy, block_info->halo_Vwy_front_top_recv, 0, halo_part);
	}
	//��寥��桃痍瞉嗆��Ｗ�max�箏����餃嚙???
	if(coord[1] != Ymax - 1)
	{
		scatter_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_vux, block_info->halo_Vux_back_top_recv, nyt + 1, halo_part);
		scatter_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_vuz, block_info->halo_Vuz_back_top_recv, nyt + 1, halo_part);
	}

	Block.x = 1;
	Block.y = 16;
	Block.z = 8;
	Grid.x = 1;
	Grid.y = (grid::owned_y + Block.y - 1)/ Block.y;
	Grid.z = (grid::slab_depth + Block.z - 1)/ Block.z;
	if(coord[0] != 0){
		scatter_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_vux, block_info->halo_Vux_right_top_recv, 0, halo_part);
		scatter_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_vwx, block_info->halo_Vwx_right_top_recv, 0, halo_part);
	}
	if(coord[0] != Xmax - 1){
		scatter_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_vuy, block_info->halo_Vuy_left_top_recv, nxt + 1, halo_part);
		scatter_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_vuz, block_info->halo_Vuz_left_top_recv, nxt + 1, halo_part);
	}
	


}

void Unpack_haloVmid(int halo_part, int *coord, blockInfo *block_info, int nxt, int nyt, int nzt, cudaStream_t stream){
	
	dim3 Block;
	dim3 Grid;
	int Xmax = PX;
	int Ymax = PY;
	int Zmax = PZ;

	Block.x = 16;
	Block.y = 1;
	Block.z = 8;
	Grid.x = (grid::owned_x + Block.x - 1)/ Block.x;
	Grid.y = 1;
	Grid.z = (grid::slab_depth + Block.z - 1)/ Block.z;
	//��寥��桃痍瞉嗆��Ｗ�min�箏����餃嚙???
	if(coord[1] != 0)
	{
		scatter_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_vuy, block_info->halo_Vuy_front_mid_recv, 0, halo_part);
		scatter_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_vwy, block_info->halo_Vwy_front_mid_recv, 0, halo_part);
	}
	//��寥��桃痍瞉嗆��Ｗ�max�箏����餃嚙???
	if(coord[1] != Ymax - 1)
	{
		scatter_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_vux, block_info->halo_Vux_back_mid_recv, nyt + 1, halo_part);
		scatter_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_vuz, block_info->halo_Vuz_back_mid_recv, nyt + 1, halo_part);
	}

	Block.x = 1;
	Block.y = 16;
	Block.z = 8;
	Grid.x = 1;
	Grid.y = (grid::owned_y + Block.y - 1)/ Block.y;
	Grid.z = (grid::slab_depth + Block.z - 1)/ Block.z;
	if(coord[0] != 0){
		scatter_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_vux, block_info->halo_Vux_right_mid_recv, 0, halo_part);
		scatter_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_vwx, block_info->halo_Vwx_right_mid_recv, 0, halo_part);
	}
	if(coord[0] != Xmax - 1){
		scatter_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_vuy, block_info->halo_Vuy_left_mid_recv, nxt + 1, halo_part);
		scatter_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_vuz, block_info->halo_Vuz_left_mid_recv, nxt + 1, halo_part);
	}
	
}

void Unpack_haloVbottom(int halo_part, int *coord, blockInfo *block_info, int nxt, int nyt, int nzt, cudaStream_t stream){
	
	dim3 Block;
	dim3 Grid;
	int Xmax = PX;
	int Ymax = PY;
	int Zmax = PZ;	


	Block.x = 16;
	Block.y = 1;
	Block.z = 8;
	Grid.x = (grid::owned_x + Block.x - 1)/ Block.x;
	Grid.y = 1;
	Grid.z = (grid::slab_depth + Block.z - 1)/ Block.z;
	//��寥��桃痍瞉嗆��Ｗ�min�箏����餃嚙???
	if(coord[1] != 0)
	{
		scatter_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_vuy, block_info->halo_Vuy_front_bottom_recv, 0, halo_part);
		scatter_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_vwy, block_info->halo_Vwy_front_bottom_recv, 0, halo_part);
	}
	//��寥��桃痍瞉嗆��Ｗ�max�箏����餃嚙???
	if(coord[1] != Ymax - 1)
	{
		scatter_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_vux, block_info->halo_Vux_back_bottom_recv, nyt + 1, halo_part);
		scatter_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_vuz, block_info->halo_Vuz_back_bottom_recv, nyt + 1, halo_part);
	}

	Block.x = 1;
	Block.y = 16;
	Block.z = 8;
	Grid.x = 1;
	Grid.y = (grid::owned_y + Block.y - 1)/ Block.y;
	Grid.z = (grid::slab_depth + Block.z - 1)/ Block.z;
	if(coord[0] != 0){
		scatter_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_vux, block_info->halo_Vux_right_bottom_recv, 0, halo_part);
		scatter_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_vwx, block_info->halo_Vwx_right_bottom_recv, 0, halo_part);
	}
	if(coord[0] != Xmax - 1){
		scatter_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_vuy, block_info->halo_Vuy_left_bottom_recv, nxt + 1, halo_part);
		scatter_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_vuz, block_info->halo_Vuz_left_bottom_recv, nxt + 1, halo_part);
	}

    Block.x = 16;
	Block.y = 8;
	Block.z = 1;
	Grid.x = (grid::owned_x + Block.x - 1)/ Block.x;
	Grid.y = (grid::owned_y + Block.y - 1)/ Block.y;
	Grid.z = 1;
	if(coord[2] != 0 && halo_part == 0){	
		scatter_halo_xy<<< Grid, Block, 0, stream >>>(block_info->d_vuz, block_info->halo_Vuz_up_recv, 0);
		scatter_halo_xy<<< Grid, Block, 0, stream >>>(block_info->d_vwz, block_info->halo_Vwz_up_recv, 0);
	}

}

void Unpack_haloTtop(int halo_part, int *coord, blockInfo *block_info, int nxt, int nyt, int nzt, cudaStream_t stream){
	
	dim3 Block;
	dim3 Grid;
	int Xmax = PX;
	int Ymax = PY;
	int Zmax = PZ;

    Block.x = 16;
	Block.y = 8;
	Block.z = 1;
	Grid.x = (grid::owned_x + Block.x - 1)/ Block.x;
	Grid.y = (grid::owned_y + Block.y - 1)/ Block.y;
	Grid.z = 1;
	//��寥��桃痍瞉嗆��抒府ax�箏����餃�����瞈∟�地lo 0  �餌蝺斤跼�Ｘ嚙???
	if(coord[2] != Zmax - 1 && halo_part == 2){	
		scatter_halo_xy<<< Grid, Block, 0, stream >>>(block_info->d_tzz, block_info->halo_Tzz_down_recv, grid::owned_z + 1);
		scatter_halo_xy<<< Grid, Block, 0, stream >>>(block_info->d_ss, block_info->halo_ss_down_recv,  grid::owned_z + 1);
	}

	Block.x = 16;
	Block.y = 1;
	Block.z = 8;
	Grid.x = (grid::owned_x + Block.x - 1)/ Block.x;
	Grid.y = 1;
	Grid.z = (grid::slab_depth + Block.z - 1)/ Block.z;
	//��寥��桃痍瞉嗆��Ｗ�min�箏����餃嚙???
	if(coord[1] != 0)
	{
		scatter_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_tyz, block_info->halo_Tyz_front_top_recv, 0, halo_part);
		scatter_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_txy, block_info->halo_Txy_front_top_recv, 0, halo_part);
	}
	//��寥��桃痍瞉嗆��Ｗ�max�箏����餃嚙???
	if(coord[1] != Ymax - 1)
	{
		scatter_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_tyy, block_info->halo_Tyy_back_top_recv, nyt + 1, halo_part);
		scatter_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_ss, block_info->halo_ss_back_top_recv,  nyt + 1, halo_part);
	}

	Block.x = 1;
	Block.y = 16;
	Block.z = 8;
	Grid.x = 1;
	Grid.y = (grid::owned_y + Block.y - 1)/ Block.y;
	Grid.z = (grid::slab_depth + Block.z - 1)/ Block.z;
	if(coord[0] != 0){
		scatter_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_txy, block_info->halo_Txy_right_top_recv, 0, halo_part);
		scatter_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_txz, block_info->halo_Txz_right_top_recv, 0, halo_part);
	}
	if(coord[0] != Xmax - 1){
		scatter_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_txx, block_info->halo_Txx_left_top_recv, nxt + 1, halo_part);
		scatter_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_ss, block_info->halo_ss_left_top_recv,  nxt + 1, halo_part);
	}
	

}

void Unpack_haloTmid(int halo_part, int *coord, blockInfo *block_info, int nxt, int nyt, int nzt, cudaStream_t stream){
	
	dim3 Block;
	dim3 Grid;
	int Xmax = PX;
	int Ymax = PY;
	int Zmax = PZ;

	Block.x = 16;
	Block.y = 1;
	Block.z = 8;
	Grid.x = (grid::owned_x + Block.x - 1)/ Block.x;
	Grid.y = 1;
	Grid.z = (grid::slab_depth + Block.z - 1)/ Block.z;
	//��寥��桃痍瞉嗆��Ｗ�min�箏����餃嚙???
	if(coord[1] != 0)
	{
		scatter_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_tyz, block_info->halo_Tyz_front_mid_recv, 0, halo_part);
		scatter_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_txy, block_info->halo_Txy_front_mid_recv, 0, halo_part);
	}
	//��寥��桃痍瞉嗆��Ｗ�max�箏����餃嚙???
	if(coord[1] != Ymax - 1)
	{
		scatter_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_tyy, block_info->halo_Tyy_back_mid_recv, nyt + 1, halo_part);
		scatter_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_ss, block_info->halo_ss_back_mid_recv,  nyt + 1, halo_part);
	}

	Block.x = 1;
	Block.y = 16;
	Block.z = 8;
	Grid.x = 1;
	Grid.y = (grid::owned_y + Block.y - 1)/ Block.y;
	Grid.z = (grid::slab_depth + Block.z - 1)/ Block.z;
	if(coord[0] != 0){
		scatter_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_txy, block_info->halo_Txy_right_mid_recv, 0, halo_part);
		scatter_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_txz, block_info->halo_Txz_right_mid_recv, 0, halo_part);
	}
	if(coord[0] != Xmax - 1){
		scatter_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_txx, block_info->halo_Txx_left_mid_recv, nxt + 1, halo_part);
		scatter_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_ss, block_info->halo_ss_left_mid_recv,  nxt + 1, halo_part);
	}
	


}

void Unpack_haloTbottom(int halo_part, int *coord, blockInfo *block_info, int nxt, int nyt, int nzt, cudaStream_t stream){
	
	dim3 Block;
	dim3 Grid;
    int Xmax = PX;
	int Ymax = PY;
	int Zmax = PZ;

	Block.x = 16;
	Block.y = 1;
	Block.z = 8;
	Grid.x = (grid::owned_x + Block.x - 1)/ Block.x;
	Grid.y = 1;
	Grid.z = (grid::slab_depth + Block.z - 1)/ Block.z;
	//��寥��桃痍瞉嗆��Ｗ�min�箏����餃嚙???
	if(coord[1] != 0)
	{
		scatter_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_tyz, block_info->halo_Tyz_front_bottom_recv, 0, halo_part);
		scatter_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_txy, block_info->halo_Txy_front_bottom_recv, 0, halo_part);
	}
	//��寥��桃痍瞉嗆��Ｗ�max�箏����餃嚙???
	if(coord[1] != Ymax - 1)
	{
		scatter_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_tyy, block_info->halo_Tyy_back_bottom_recv, nyt + 1, halo_part);
		scatter_halo_xz <<< Grid, Block, 0, stream >>>(block_info->d_ss, block_info->halo_ss_back_bottom_recv,  nyt + 1, halo_part);
	}

	Block.x = 1;
	Block.y = 16;
	Block.z = 8;
	Grid.x = 1;
	Grid.y = (grid::owned_y + Block.y - 1)/ Block.y;
	Grid.z = (grid::slab_depth + Block.z - 1)/ Block.z;
	if(coord[0] != 0){
		scatter_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_txy, block_info->halo_Txy_right_bottom_recv, 0, halo_part);
		scatter_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_txz, block_info->halo_Txz_right_bottom_recv, 0, halo_part);
	}
	if(coord[0] != Xmax - 1){
		scatter_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_txx, block_info->halo_Txx_left_bottom_recv, nxt + 1, halo_part);
		scatter_halo_yz <<< Grid, Block, 0, stream >>>(block_info->d_ss, block_info->halo_ss_left_bottom_recv,  nxt + 1, halo_part);
	}

    Block.x = 16;
	Block.y = 8;
	Block.z = 1;
	Grid.x = (grid::owned_x + Block.x - 1)/ Block.x;
	Grid.y = (grid::owned_y + Block.y - 1)/ Block.y;
	Grid.z = 1;
	if(coord[2] != 0 && halo_part == 0){	
		scatter_halo_xy<<< Grid, Block, 0, stream >>>(block_info->d_txz, block_info->halo_Txz_up_recv, 0);
		scatter_halo_xy<<< Grid, Block, 0, stream >>>(block_info->d_tyz, block_info->halo_Tyz_up_recv, 0);
	}

}
//*************************************************************************************************************************
//*************************************************************************************************************************
void callCUDAKernel(blockInfo *parameter, float DT, float F0, int *coord, int myid, int up, int down, int back, int forward, int left, int right, MPI_Comm MCW, int sx, int sy, int sz, int NT)
{
	const float T0 = 1.2 / F0;
	const int nxt = grid::owned_x, nyt = grid::owned_y, nzt = grid::slab_depth;
	const grid::Bounds bounds = grid::update_bounds(coord);
	dim3 Blocksize(BLOCK_SIZE_X, BLOCK_SIZE_Y, BLOCK_SIZE_Z);
	dim3 Gridsize(divUp(nxt, Blocksize.x), divUp(nyt, Blocksize.y), divUp(nzt, Blocksize.z));
	size_t mem_sizexoy = nxt * nyt * sizeof(data_t);
	size_t mem_sizexoz = nxt * nzt * sizeof(data_t);
	size_t mem_sizeyoz = nyt * nzt * sizeof(data_t);
	const bool receiver_rank = coord[0] == sx / nxt && coord[1] == sy / nyt;
	const bool source_rank = receiver_rank && coord[2] == sz / grid::owned_z;
	const int source_x = 1 + sx % nxt, source_y = 1 + sy % nyt;
	const int source_z = 1 + sz % grid::owned_z;
	const int source_cell = (source_z * grid::pitch_y + source_y) * grid::pitch_x + source_x;
	float **trace = receiver_rank ? space2d(grid::owned_z, NT) : nullptr;
	float ***txx3d = space3d(grid::owned_z, nyt, nxt);
	const size_t cell_count = size_t(grid::pitch_x) * grid::pitch_y * grid::padded_z;
	half *h_txx = (half *)calloc(cell_count, sizeof(half));
	//convey V halo size
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vux_down_pack), mem_sizexoy));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vuy_down_pack), mem_sizexoy));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vuz_up_pack), mem_sizexoy));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vwz_up_pack), mem_sizexoy));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Txz_up_pack), mem_sizexoy));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Tyz_up_pack), mem_sizexoy));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Tzz_down_pack), mem_sizexoy));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_ss_down_pack), mem_sizexoy));
	//top
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vux_right_top_pack), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vux_back_top_pack), mem_sizexoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vuy_left_top_pack), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vuy_front_top_pack), mem_sizexoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vuz_left_top_pack), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vuz_back_top_pack), mem_sizexoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vwx_right_top_pack), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vwy_front_top_pack), mem_sizexoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Txx_left_top_pack), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Txy_right_top_pack), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Txy_front_top_pack), mem_sizexoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Txz_right_top_pack), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Tyy_back_top_pack), mem_sizexoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Tyz_front_top_pack), mem_sizexoz));
  	CUDA_CHECK(cudaMalloc(&(parameter->halo_ss_left_top_pack), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_ss_back_top_pack), mem_sizexoz));
	//mid
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vux_right_mid_pack), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vux_back_mid_pack), mem_sizexoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vuy_left_mid_pack), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vuy_front_mid_pack), mem_sizexoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vuz_left_mid_pack), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vuz_back_mid_pack), mem_sizexoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vwx_right_mid_pack), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vwy_front_mid_pack), mem_sizexoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Txx_left_mid_pack), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Txy_right_mid_pack), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Txy_front_mid_pack), mem_sizexoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Txz_right_mid_pack), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Tyy_back_mid_pack), mem_sizexoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Tyz_front_mid_pack), mem_sizexoz));
  	CUDA_CHECK(cudaMalloc(&(parameter->halo_ss_left_mid_pack), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_ss_back_mid_pack), mem_sizexoz));
	//bottom
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vux_right_bottom_pack), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vux_back_bottom_pack), mem_sizexoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vuy_left_bottom_pack), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vuy_front_bottom_pack), mem_sizexoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vuz_left_bottom_pack), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vuz_back_bottom_pack), mem_sizexoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vwx_right_bottom_pack), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vwy_front_bottom_pack), mem_sizexoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Txx_left_bottom_pack), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Txy_right_bottom_pack), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Txy_front_bottom_pack), mem_sizexoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Txz_right_bottom_pack), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Tyy_back_bottom_pack), mem_sizexoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Tyz_front_bottom_pack), mem_sizexoz));
  	CUDA_CHECK(cudaMalloc(&(parameter->halo_ss_left_bottom_pack), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_ss_back_bottom_pack), mem_sizexoz));
	//convey T halo size
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vuz_up_recv), mem_sizexoy));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vwz_up_recv), mem_sizexoy));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Txz_up_recv), mem_sizexoy));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Tyz_up_recv), mem_sizexoy));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vux_down_recv), mem_sizexoy));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vuy_down_recv), mem_sizexoy));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Tzz_down_recv), mem_sizexoy));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_ss_down_recv), mem_sizexoy));
	//top
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vux_right_top_recv), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vux_back_top_recv), mem_sizexoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vuy_left_top_recv), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vuy_front_top_recv), mem_sizexoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vuz_left_top_recv), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vuz_back_top_recv), mem_sizexoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vwx_right_top_recv), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vwy_front_top_recv), mem_sizexoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Txx_left_top_recv), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Txy_right_top_recv), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Txy_front_top_recv), mem_sizexoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Txz_right_top_recv), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Tyy_back_top_recv), mem_sizexoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Tyz_front_top_recv), mem_sizexoz));
  	CUDA_CHECK(cudaMalloc(&(parameter->halo_ss_left_top_recv), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_ss_back_top_recv), mem_sizexoz));
	//mid
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vux_right_mid_recv), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vux_back_mid_recv), mem_sizexoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vuy_left_mid_recv), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vuy_front_mid_recv), mem_sizexoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vuz_left_mid_recv), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vuz_back_mid_recv), mem_sizexoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vwx_right_mid_recv), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vwy_front_mid_recv), mem_sizexoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Txx_left_mid_recv), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Txy_right_mid_recv), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Txy_front_mid_recv), mem_sizexoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Txz_right_mid_recv), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Tyy_back_mid_recv), mem_sizexoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Tyz_front_mid_recv), mem_sizexoz));
  	CUDA_CHECK(cudaMalloc(&(parameter->halo_ss_left_mid_recv), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_ss_back_mid_recv), mem_sizexoz));
	//bottom
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vux_right_bottom_recv), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vux_back_bottom_recv), mem_sizexoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vuy_left_bottom_recv), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vuy_front_bottom_recv), mem_sizexoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vuz_left_bottom_recv), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vuz_back_bottom_recv), mem_sizexoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vwx_right_bottom_recv), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Vwy_front_bottom_recv), mem_sizexoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Txx_left_bottom_recv), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Txy_right_bottom_recv), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Txy_front_bottom_recv), mem_sizexoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Txz_right_bottom_recv), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Tyy_back_bottom_recv), mem_sizexoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_Tyz_front_bottom_recv), mem_sizexoz));
  	CUDA_CHECK(cudaMalloc(&(parameter->halo_ss_left_bottom_recv), mem_sizeyoz));
	CUDA_CHECK(cudaMalloc(&(parameter->halo_ss_back_bottom_recv), mem_sizexoz));
	cudaStream_t compute_stream;
	CUDA_CHECK(cudaStreamCreate(&compute_stream));
	// Array order follows local z. Start with the middle slab as in the original pipeline.
	enum { bottom, mid, top };
	const int order[] = {mid, top, bottom};
	const decltype(&Pack_haloTbottom) pack_t[] = {Pack_haloTbottom, Pack_haloTmid, Pack_haloTtop};
	const decltype(&Pack_haloVbottom) pack_v[] = {Pack_haloVbottom, Pack_haloVmid, Pack_haloVtop};
	const decltype(&Unpack_haloTbottom) unpack_t[] = {Unpack_haloTbottom, Unpack_haloTmid, Unpack_haloTtop};
	const decltype(&Unpack_haloVbottom) unpack_v[] = {Unpack_haloVbottom, Unpack_haloVmid, Unpack_haloVtop};
	using Transfer = decltype(&Send_halo_bottom_T);
	const Transfer send_t[] = {Send_halo_bottom_T, Send_halo_mid_T, Send_halo_top_T};
	const Transfer recv_t[] = {Recv_halo_bottom_T, Recv_halo_mid_T, Recv_halo_top_T};
	const Transfer send_v[] = {Send_halo_bottom_V, Send_halo_mid_V, Send_halo_top_V};
	const Transfer recv_v[] = {Recv_halo_bottom_V, Recv_halo_mid_V, Recv_halo_top_V};
	auto post = [&](Transfer transfer, HaloRequests &requests) {
		transfer(myid, coord, parameter, requests.sends, requests.receives,
		         &requests.send_count, &requests.recv_count, up, down, back, forward,
		         left, right, MCW, nxt, nyt, nzt);
	};
	HaloRequests stress[grid::slab_count], velocity[grid::slab_count];

	for (int it = 0; it < NT; ++it) {
		if (source_rank && it % MM == 0) {
			float tt = it * DT;
			float amplitude = -(1 - 2 * PI * PI * F0 * F0 * (tt - T0) * (tt - T0))
			                  * exp(-PI * PI * F0 * F0 * (tt - T0) * (tt - T0));
			Source<<<1, 1, 0, compute_stream>>>(parameter->d_txx, parameter->d_tyy, parameter->d_tzz, amplitude, source_cell);
			if (it % 100 == 0) printf("it=%d\n", it);
		}
		for (int part : order) {
			post(recv_t[part], stress[part]);
			post(recv_v[part], velocity[part]);
			pack_t[part](myid, part, coord, parameter, nxt, nyt, nzt, compute_stream);
		}
		// CUDA-aware MPI may read the buffer immediately on entry to Isend.
		CUDA_CHECK(cudaStreamSynchronize(compute_stream));
		for (int part : order) post(send_t[part], stress[part]);

		for (int part : order) {
			stress[part].wait();
			unpack_t[part](part, coord, parameter, nxt, nyt, nzt, compute_stream);
			FD_V<<<Gridsize, Blocksize, 0, compute_stream>>>(
				parameter->d_vux, parameter->d_vuy, parameter->d_vuz, parameter->d_txx, parameter->d_tyy, parameter->d_tzz,
				parameter->d_txz, parameter->d_txy, parameter->d_tyz, parameter->d_pmlxSxx, parameter->d_pmlySxy,
				parameter->d_pmlzSxz, parameter->d_pmlxSxy, parameter->d_pmlySyy, parameter->d_pmlzSyz, parameter->d_pmlxSxz,
				parameter->d_pmlySyz, parameter->d_pmlzSzz, parameter->d_SXxx, parameter->d_SXxy, parameter->d_SXxz,
				parameter->d_SYxy, parameter->d_SYyy, parameter->d_SYyz, parameter->d_SZxz, parameter->d_SZyz,
				parameter->d_SZzz, parameter->d_e_dxi, parameter->d_dxi, parameter->d_e_dxi2, parameter->d_dxi2,
				parameter->d_e_dyj, parameter->d_dyj, parameter->d_e_dyj2, parameter->d_dyj2, parameter->d_e_dzk,
				parameter->d_dzk, parameter->d_dzk2, parameter->d_e_dzk2, parameter->d_ss, parameter->d_vwx, parameter->d_vwy,
				parameter->d_vwz, parameter->d_vwx2, parameter->d_vwy2, parameter->d_vwz2, parameter->d_SXss,
				parameter->d_SYss, parameter->d_SZss, parameter->d_pmlxss, parameter->d_pmlyss, parameter->d_pmlzss,
				parameter->d_VelocityWParameter1x, parameter->d_VelocityWParameter1y, parameter->d_VelocityWParameter1z,
				parameter->d_VelocityWParameter2x, parameter->d_VelocityWParameter2y, parameter->d_VelocityWParameter2z,
				parameter->d_VelocityWParameter3x, parameter->d_VelocityWParameter3y, parameter->d_VelocityWParameter3z,
				parameter->d_VelocityUParameter1x, parameter->d_VelocityUParameter1y, parameter->d_VelocityUParameter1z,
				parameter->d_VelocityUParameter2x, parameter->d_VelocityUParameter2y, parameter->d_VelocityUParameter2z, DT,
				grid::pitch_x, grid::pitch_y, nzt, part, bounds);
			pack_v[part](myid, part, coord, parameter, nxt, nyt, nzt, compute_stream);
			CUDA_CHECK(cudaStreamSynchronize(compute_stream));
			post(send_v[part], velocity[part]);
		}
		for (int part : order) {
			velocity[part].wait();
			unpack_v[part](part, coord, parameter, nxt, nyt, nzt, compute_stream);
			FD_T<<<Gridsize, Blocksize, 0, compute_stream>>>(
				parameter->d_vux, parameter->d_vuy, parameter->d_vuz, parameter->d_txx, parameter->d_tzz, parameter->d_tyy,
				parameter->d_txz, parameter->d_txy, parameter->d_tyz, parameter->d_pmlxVux, parameter->d_pmlyVuy,
				parameter->d_pmlzVuz, parameter->d_pmlxVuy, parameter->d_pmlyVux, parameter->d_pmlyVuz, parameter->d_pmlzVuy,
				parameter->d_pmlzVux, parameter->d_pmlxVuz, parameter->d_Vuxx, parameter->d_Vuxy, parameter->d_Vuxz,
				parameter->d_Vuyx, parameter->d_Vuyy, parameter->d_Vuyz, parameter->d_Vuzx, parameter->d_Vuzy,
				parameter->d_Vuzz, parameter->d_e_dxi, parameter->d_dxi, parameter->d_e_dxi2, parameter->d_dxi2,
				parameter->d_e_dyj2, parameter->d_dyj2, parameter->d_e_dyj, parameter->d_dyj, parameter->d_dzk2,
				parameter->d_e_dzk2, parameter->d_e_dzk, parameter->d_dzk, parameter->d_Vwxx, parameter->d_Vwyy,
				parameter->d_Vwzz, parameter->d_vwx, parameter->d_vwy, parameter->d_vwz, parameter->d_ss,
				parameter->d_pmlxVwx, parameter->d_pmlyVwy, parameter->d_pmlzVwz, parameter->d_PressParameter1,
				parameter->d_PressParameter2, parameter->d_StressParameter1, parameter->d_StressParameter2,
				parameter->d_StressParameter3, parameter->d_StressParameterxy, parameter->d_StressParameterxz,
				parameter->d_StressParameteryz, DT, grid::pitch_x, grid::pitch_y, nzt, part, bounds);
		}
		// This also completes unpacking before receives reuse the buffers next step.
		CUDA_CHECK(cudaStreamSynchronize(compute_stream));
		const bool snapshot = coord[1] == 1 && (it == 1000 || it == 2000 || it == 3000);
		if (receiver_rank || snapshot)
			CUDA_CHECK(cudaMemcpy(h_txx, parameter->d_txx, cell_count * sizeof(half), cudaMemcpyDeviceToHost));
		if (receiver_rank) {
			for (int z = 0; z < grid::owned_z; ++z)
				trace[z][it] = h_txx[((z + 1) * grid::pitch_y + source_y) * grid::pitch_x + source_x];
		}
		if (snapshot) {
			for (int z = 0; z < grid::owned_z; ++z)
				for (int y = 0; y < nyt; ++y)
					for (int x = 0; x < nxt; ++x)
						txx3d[z][y][x] = h_txx[((z + 1) * grid::pitch_y + y + 1) * grid::pitch_x + x + 1];
			char name[64];
			snprintf(name, sizeof(name), "txxpro%d %d.dat", myid, it);
			wfile3d(name, txx3d, grid::owned_z, nyt, nxt);
		}
	}
	if (receiver_rank) {
		char name[64] = "sisx.dat";
		if (coord[2] > 0) snprintf(name, sizeof(name), "sisx%d.dat", coord[2] + 1);
		wfile(name, trace, grid::owned_z, NT);
		free_space2d(trace, grid::owned_z);
	}
	CUDA_CHECK(cudaStreamDestroy(compute_stream));
	//free
	cudaFree(parameter->halo_Vuz_up_pack);
	cudaFree(parameter->halo_Vwz_up_pack);
	cudaFree(parameter->halo_Txz_up_pack);
	cudaFree(parameter->halo_Tyz_up_pack);
	cudaFree(parameter->halo_Vuz_up_recv);
	cudaFree(parameter->halo_Vwz_up_recv);
	cudaFree(parameter->halo_Txz_up_recv);
	cudaFree(parameter->halo_Tyz_up_recv);
	cudaFree(parameter->halo_Vux_down_pack);
	cudaFree(parameter->halo_Vuy_down_pack);
	cudaFree(parameter->halo_Tzz_down_pack);
	cudaFree(parameter->halo_ss_down_pack);
	cudaFree(parameter->halo_Vux_down_recv);
	cudaFree(parameter->halo_Vuy_down_recv);
	cudaFree(parameter->halo_Tzz_down_recv);
	cudaFree(parameter->halo_ss_down_recv);
	//top
	cudaFree(parameter->halo_Vux_right_top_pack);
	cudaFree(parameter->halo_Vux_back_top_pack);
	cudaFree(parameter->halo_Vuy_left_top_pack);
	cudaFree(parameter->halo_Vuy_front_top_pack);
	cudaFree(parameter->halo_Vuz_left_top_pack);
	cudaFree(parameter->halo_Vuz_back_top_pack);
	cudaFree(parameter->halo_Vwx_right_top_pack);
	cudaFree(parameter->halo_Vwy_front_top_pack);
	cudaFree(parameter->halo_Txx_left_top_pack);
	cudaFree(parameter->halo_Txy_right_top_pack);
	cudaFree(parameter->halo_Txy_front_top_pack);
	cudaFree(parameter->halo_Txz_right_top_pack);
	cudaFree(parameter->halo_Tyy_back_top_pack);
	cudaFree(parameter->halo_Tyz_front_top_pack);
  	cudaFree(parameter->halo_ss_left_top_pack);
	cudaFree(parameter->halo_ss_back_top_pack);
	cudaFree(parameter->halo_Vux_right_top_recv);
	cudaFree(parameter->halo_Vux_back_top_recv);
	cudaFree(parameter->halo_Vuy_left_top_recv);
	cudaFree(parameter->halo_Vuy_front_top_recv);
	cudaFree(parameter->halo_Vuz_left_top_recv);
	cudaFree(parameter->halo_Vuz_back_top_recv);
	cudaFree(parameter->halo_Vwx_right_top_recv);
	cudaFree(parameter->halo_Vwy_front_top_recv);
	cudaFree(parameter->halo_Txx_left_top_recv);
	cudaFree(parameter->halo_Txy_right_top_recv);
	cudaFree(parameter->halo_Txy_front_top_recv);
	cudaFree(parameter->halo_Txz_right_top_recv);
	cudaFree(parameter->halo_Tyy_back_top_recv);
	cudaFree(parameter->halo_Tyz_front_top_recv);
  	cudaFree(parameter->halo_ss_left_top_recv);
	cudaFree(parameter->halo_ss_back_top_recv);
	//mid
	cudaFree(parameter->halo_Vux_right_mid_pack);
	cudaFree(parameter->halo_Vux_back_mid_pack);
	cudaFree(parameter->halo_Vuy_left_mid_pack);
	cudaFree(parameter->halo_Vuy_front_mid_pack);
	cudaFree(parameter->halo_Vuz_left_mid_pack);
	cudaFree(parameter->halo_Vuz_back_mid_pack);
	cudaFree(parameter->halo_Vwx_right_mid_pack);
	cudaFree(parameter->halo_Vwy_front_mid_pack);
	cudaFree(parameter->halo_Txx_left_mid_pack);
	cudaFree(parameter->halo_Txy_right_mid_pack);
	cudaFree(parameter->halo_Txy_front_mid_pack);
	cudaFree(parameter->halo_Txz_right_mid_pack);
	cudaFree(parameter->halo_Tyy_back_mid_pack);
	cudaFree(parameter->halo_Tyz_front_mid_pack);
  	cudaFree(parameter->halo_ss_left_mid_pack);
	cudaFree(parameter->halo_ss_back_mid_pack);
	cudaFree(parameter->halo_Vux_right_mid_recv);
	cudaFree(parameter->halo_Vux_back_mid_recv);
	cudaFree(parameter->halo_Vuy_left_mid_recv);
	cudaFree(parameter->halo_Vuy_front_mid_recv);
	cudaFree(parameter->halo_Vuz_left_mid_recv);
	cudaFree(parameter->halo_Vuz_back_mid_recv);
	cudaFree(parameter->halo_Vwx_right_mid_recv);
	cudaFree(parameter->halo_Vwy_front_mid_recv);
	cudaFree(parameter->halo_Txx_left_mid_recv);
	cudaFree(parameter->halo_Txy_right_mid_recv);
	cudaFree(parameter->halo_Txy_front_mid_recv);
	cudaFree(parameter->halo_Txz_right_mid_recv);
	cudaFree(parameter->halo_Tyy_back_mid_recv);
	cudaFree(parameter->halo_Tyz_front_mid_recv);
  	cudaFree(parameter->halo_ss_left_mid_recv);
	cudaFree(parameter->halo_ss_back_mid_recv);
	//bottom
	cudaFree(parameter->halo_Vux_right_bottom_pack);
	cudaFree(parameter->halo_Vux_back_bottom_pack);
	cudaFree(parameter->halo_Vuy_left_bottom_pack);
	cudaFree(parameter->halo_Vuy_front_bottom_pack);
	cudaFree(parameter->halo_Vuz_left_bottom_pack);
	cudaFree(parameter->halo_Vuz_back_bottom_pack);
	cudaFree(parameter->halo_Vwx_right_bottom_pack);
	cudaFree(parameter->halo_Vwy_front_bottom_pack);
	cudaFree(parameter->halo_Txx_left_bottom_pack);
	cudaFree(parameter->halo_Txy_right_bottom_pack);
	cudaFree(parameter->halo_Txy_front_bottom_pack);
	cudaFree(parameter->halo_Txz_right_bottom_pack);
	cudaFree(parameter->halo_Tyy_back_bottom_pack);
	cudaFree(parameter->halo_Tyz_front_bottom_pack);
  	cudaFree(parameter->halo_ss_left_bottom_pack);
	cudaFree(parameter->halo_ss_back_bottom_pack);
	cudaFree(parameter->halo_Vux_right_bottom_recv);
	cudaFree(parameter->halo_Vux_back_bottom_recv);
	cudaFree(parameter->halo_Vuy_left_bottom_recv);
	cudaFree(parameter->halo_Vuy_front_bottom_recv);
	cudaFree(parameter->halo_Vuz_left_bottom_recv);
	cudaFree(parameter->halo_Vuz_back_bottom_recv);
	cudaFree(parameter->halo_Vwx_right_bottom_recv);
	cudaFree(parameter->halo_Vwy_front_bottom_recv);
	cudaFree(parameter->halo_Txx_left_bottom_recv);
	cudaFree(parameter->halo_Txy_right_bottom_recv);
	cudaFree(parameter->halo_Txy_front_bottom_recv);
	cudaFree(parameter->halo_Txz_right_bottom_recv);
	cudaFree(parameter->halo_Tyy_back_bottom_recv);
	cudaFree(parameter->halo_Tyz_front_bottom_recv);
  	cudaFree(parameter->halo_ss_left_bottom_recv);
	cudaFree(parameter->halo_ss_back_bottom_recv);
	free_space3d(txx3d, grid::owned_z, nyt);
	free(h_txx);
}
//*************************************************************************************************************************
//*************************************************************************************************************************
