//----------------------------------------------------------------------------------------
// 测试并行
//---------------------------------------------------------------------------
// 运行时间3000有频散
#pragma hdrstop
//---------------------------------------------------------------------------
// #pragma argsused
// #define SW9
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <athread.h>
#include <stdio.h>
#include <mpi.h>
// #define LWPF_UNITS U(test)
//  定义xyz方向的进程数
#define PX 3
#define PY 3
#define PZ 3
#define tran 1 // MPI过渡带宽度
#define PI 3.1415926535
#define e 2.718281828

// lwpf
// #define LWPF_UNITS U(test)
// #include "lwpf3/lwpf.h"
// #define sizeSlavez 25
float *rho_ext, *txx, *tyy, *tzz, *txy, *txz, *tyz, *ss, *dxi, *dxi2, *dyj, *dyj2, *dzk, *dzk2, *vx, *vy, *vz, *vwx, *vwy, *vwz, *vwx2, *vwy2, *vwz2, *mu_ext, *lamda2u_ext, *lamda_ext, *muxy, *muxz, *muyz, *edxi, *edxi2, *edyj, *edyj2, *edzk, *edzk2;
float *pmlxSxx, *pmlySxy, *pmlzSxz, *pmlxSxy, *pmlySyy, *pmlzSyz, *pmlxSxz, *pmlySyz, *pmlzSzz, *pmlxss, *pmlyss, *pmlzss;
float *DxSxxPre, *DySxyPre, *DzSxzPre, *DxSxyPre, *DySyyPre, *DzSyzPre, *DxSxzPre, *DySyzPre, *DzSzzPre, *DxssPre, *DyssPre, *DzssPre;
float *pmlxVx, *pmlyVy, *pmlzVz, *pmlzVx, *pmlxVz, *pmlyVx, *pmlxVy, *pmlzVy, *pmlyVz, *pmlxVwx, *pmlyVwy, *pmlzVwz;
float *DxVxPre, *DyVyPre, *DzVzPre, *DyVxPre, *DxVyPre, *DzVxPre, *DxVzPre, *DzVyPre, *DyVzPre, *DxvwxPre, *DyvwyPre, *DzvwzPre;
float *M, *C, *HH, *H2u, *C1, *C2, *rhof; // rhof孔隙流体密度
float H, DT;
int nxt, nyt, nzt, it;
int myid;
// 每个进程的前后左右上下
int back, forward, left, right;
extern SLAVE_FUN(funVelocity)();
extern SLAVE_FUN(funStress)();
float **space2d(int nr, int nc);
float ***space3d(int nr, int ny, int nc);
void free_space2d(float **a, int nr);
void free_space3d(float ***b, int nr, int ny);
void wfile(char filename[], float **data, int nr, int nc);
void wfile3d(char filename[], float ***data, int nr, int ny, int nc);
void wfile3dy(char filename[], float ***data, int nr, int ny, int nc);
void wfile1d(char filename[], float *data, int nr);
void create_model(float *vp, float *vs, float *rho, float *vf, float *rhof, float *mu, int nr, int ny, int nc, int myid, int coord[], float *rhos, float *M, float *C, float *C1, float *C2, float *HH, float *H2u);
int main(int argc, char **argv)
{
    // 给定参数
    int nx = 180; // x方向网格点数%%%%%
    int ny = 180; // y方向网格点数%%%%%
    int nz = 300; // z方向网格点数%%%%
    int NP = 30;  // pml层网格点数
    int i = 0;
    int sx = nx / 2 + NP; // 震源坐标点号
    int sy = ny / 2 + NP;
    int sz = 20 + NP;
    int NX_ext = nx + 2 * NP;
    int NY_ext = ny + 2 * NP;
    int NZ_ext = nz + 2 * NP;
    int NT = 3500; // 空间步长5%%%
    H = 0.01;      // z轴步长
    float RC = 0.000001;
    float DP = NP * H;
    DT = 1.0 * pow(10, -6);      // 时间步长%%%%
    double F0 = 10 * pow(10, 3); // 震源主频,主频太高会造成频散
    float T0 = 1.2 / F0;
    double Vpmax = 4270.0; // 模型最大纵波速度,用于稳定性计算
    double Vpmin = 1500.0; // 模型最小纵波速度,用于控制数值频散
    double Vsmax = 2650.0;
    double Vsmin = 1500.0;
    float *vs; // 初始模型横波速度
    float *vp; // 初始模型纵波速度
    float *vf; // 孔隙流体速度
    float *rhos;
    float **sis_vx;
    float **sis_x2;
    float **sis_x3;
    float **sis_x; // 地震记录x分量     波形记录-二维数据
    float **sis_y; // 地震记录y分量
    float **sis_z; // 地震记录z分量
    float ***txx3d;

    float tt, x, y, z, xoleft, xoright, yoleft, yoright, zoleft, zoright, d0 = 0.0f;
    float v0, y5, y6, y7, y8, y9, y10, y11, y12, y13;
    float xx1, xy1, xz1, yx2, yy2, yz2, zx3, zy3, zz3, best_dt;
    int ix, iy, iz;
    // mpi初始化
    MPI_Comm MCW, MC1;
    int numersize;
    MPI_Init(&argc, &argv);
    MPI_Status status;
    MPI_Comm_rank(MPI_COMM_WORLD, &myid);
    MPI_Comm_size(MPI_COMM_WORLD, &numersize);
    MPI_Comm_dup(MPI_COMM_WORLD, &MCW);
    MPI_Request request[4];
    // 定义维度进程 周期 坐标 排序 错误信息
    int back, forward, left, right, up, down;
    int dim[3], period[3], coord[3], reorder, err;
    dim[0] = PX;
    dim[1] = PY;
    dim[2] = PZ;
    reorder = 1;
    // x y z 都是非周期环面
    period[0] = 0;
    period[1] = 0;
    period[2] = 0;
    // xyz方向每个进程中有多少个网格
    nxt = NX_ext / PX;
    nyt = NY_ext / PY;
    nzt = NZ_ext / PZ;
    printf("nxt = %d  nyt = %d   nzt = %d\n", nxt, nyt, nzt);
    // 计算点源所在的进程 向上取整数
    int x0pro, y0pro, z0pro;
    x0pro = (sx + nxt - 1) / nxt;
    y0pro = (sy + nyt - 1) / nyt;
    z0pro = (sz + nzt - 1) / nzt;
    // 计算点源所在进程的索引
    int sxnew, synew, sznew;
    sxnew = (sx % nxt) - 1;
    synew = (sy % nyt) - 1;
    sznew = (sz % nzt);
    // 创建笛卡尔拓扑
    err = MPI_Cart_create(MCW, 3, dim, period, reorder, &MC1);
    // 得到拓扑结构的标识 之后能通过标识来吧对应的数据放入对应的进程中  eg. 之后进行数据通信的时候，对本进程想要往左边进程传递数据 只需要调用left
    err = MPI_Cart_shift(MC1, 0, 1, &left, &right);
    err = MPI_Cart_shift(MC1, 1, 1, &back, &forward);
    err = MPI_Cart_shift(MC1, 2, 1, &down, &up);
    err = MPI_Cart_coords(MC1, myid, 3, coord);
    printf("rank = %d\t  coord[0] = %d\t  coord[1] = %d\t   coord[2] = %d\t   left = %d\t  right = %d\t  back = %d\t  forward = %d\t  up = %d\t down = %d\n", myid, coord[0], coord[1], coord[2], left, right, back, forward, up, down);
    vs = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    vp = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    rho_ext = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    vf = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    rhof = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    rhos = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    mu_ext = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    M = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    C = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    HH = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    H2u = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    C1 = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    C2 = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    int coordx = coord[0];
    int coordy = coord[1];
    int coordz = coord[2];
    create_model(vp, vs, rho_ext, vf, rhof, mu_ext, nzt, nyt, nxt, myid, coord, rhos, M, C, C1, C2, HH, H2u);
    // 数据扩充，加上吸收边界
    dxi = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    dxi2 = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    dyj = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    dyj2 = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    dzk = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    dzk2 = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    memset(dxi, 0, nzt * nyt * nxt * sizeof(float));
    memset(dxi2, 0, nzt * nyt * nxt * sizeof(float));
    memset(dyj, 0, nzt * nyt * nxt * sizeof(float));
    memset(dyj2, 0, nzt * nyt * nxt * sizeof(float));
    memset(dzk, 0, nzt * nyt * nxt * sizeof(float));
    memset(dzk2, 0, nzt * nyt * nxt * sizeof(float));
    muxy = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    muxz = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    muyz = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    memset(muxy, 0, nzt * nyt * nxt * sizeof(float));
    memset(muxz, 0, nzt * nyt * nxt * sizeof(float));
    memset(muyz, 0, nzt * nyt * nxt * sizeof(float));
    edxi = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    edxi2 = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    edyj = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    edyj2 = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    edzk = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    edzk2 = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    memset(edxi, 0, nzt * nyt * nxt * sizeof(float));
    memset(edxi2, 0, nzt * nyt * nxt * sizeof(float));
    memset(edyj, 0, nzt * nyt * nxt * sizeof(float));
    memset(edyj2, 0, nzt * nyt * nxt * sizeof(float));
    memset(edzk, 0, nzt * nyt * nxt * sizeof(float));
    memset(edzk2, 0, nzt * nyt * nxt * sizeof(float));
    //(xoleft,xoright)模型的物理边界—不算PML
    xoleft = DP;
    xoright = (nxt - 1) * H - DP;
    yoleft = DP;
    yoright = (nyt - 1) * H - DP;
    zoleft = DP;
    zoright = (nzt - 1) * H - DP;
    // 检查左边界
    if ((left == -1) && (right >= 0) && (back >= 0) && (forward >= 0) && (up >= 0) && (down >= 0))
    {
        for (iz = 0; iz < nzt; iz++)
            for (iy = 0; iy < nyt; iy++)
                for (ix = 0; ix < nxt; ix++)
                {
                    int pmlindex = iz * nxt * nyt + iy * nxt + ix;
                    x = ix * H;
                    y = iy * H;
                    z = iz * H;
                    if (x >= 0 && x < xoleft)
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        dxi[pmlindex] = d0 * pow(((xoleft - x) / DP), 2);
                        dxi2[pmlindex] = d0 * pow(((xoleft - x - 0.5 * H) / DP), 2);
                    }
                }
    }
    if ((left == -1) && (right >= 0) && (back >= 0) && (forward >= 0) && (up == -1) && (down >= 0))
    {
        for (iz = 0; iz < nzt; iz++)
            for (iy = 0; iy < nyt; iy++)
                for (ix = 0; ix < nxt; ix++)
                {
                    x = ix * H;
                    y = iy * H;
                    z = iz * H;
                    int pmlindex = iz * nxt * nyt + iy * nxt + ix;
                    if (x >= 0 && x < xoleft)
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        dxi[pmlindex] = d0 * pow(((xoleft - x) / DP), 2);
                        dxi2[pmlindex] = d0 * pow(((xoleft - x - 0.5 * H) / DP), 2);
                    }
                    if ((x >= 0 && x < nxt * H) && (y >= 0 && y < nyt * H) && (z >= zoright && z < nzt * H))
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        dzk[pmlindex] = d0 * pow(((z - zoright) / DP), 2);
                        dzk2[pmlindex] = d0 * pow(((z + 0.5 * H - zoright) / DP), 2);
                    }
                }
    }
    if ((left == -1) && (right >= 0) && (back >= 0) && (forward >= 0) && (up >= 0) && (down == -1))
    {
        for (iz = 0; iz < nzt; iz++)
            for (iy = 0; iy < nyt; iy++)
                for (ix = 0; ix < nxt; ix++)
                {
                    x = ix * H;
                    y = iy * H;
                    z = iz * H;
                    int pmlindex = iz * nxt * nyt + iy * nxt + ix;
                    if (x >= 0 && x < xoleft)
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        dxi[pmlindex] = d0 * pow(((xoleft - x) / DP), 2);
                        dxi2[pmlindex] = d0 * pow(((xoleft - x - 0.5 * H) / DP), 2);
                    }
                    if ((x >= 0 && x < nxt * H) && (y >= 0 && y < nyt * H) && (z >= 0 && z < zoleft))
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        // d0=3.0*v0*(8.0/15.0-3.0/100.0*NP+NP*NP/1500.0)/H;
                        dzk[pmlindex] = d0 * pow(((zoleft - z) / DP), 2);
                        dzk2[pmlindex] = d0 * pow(((zoleft - z - 0.5 * H) / DP), 2);
                    }
                }
    }
    //======================================================
    if ((left == -1) && (right >= 0) && (back == -1) && (forward >= 0) && (up >= 0) && (down >= 0))
    {
        for (iz = 0; iz < nzt; iz++)
            for (iy = 0; iy < nyt; iy++)
                for (ix = 0; ix < nxt; ix++)
                {
                    x = ix * H;
                    y = iy * H;
                    z = iz * H;
                    int pmlindex = iz * nxt * nyt + iy * nxt + ix;
                    if (x >= 0 && x < xoleft)
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        dxi[pmlindex] = d0 * pow(((xoleft - x) / DP), 2);
                        dxi2[pmlindex] = d0 * pow(((xoleft - x - 0.5 * H) / DP), 2);
                    }
                    if ((x >= 0 && x < nxt * H) && (y >= 0 && y < yoleft) && (z >= 0 && z < nzt * H))
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        // d0=3.0*v0*(8.0/15.0-3.0/100.0*NP+NP*NP/1500.0)/H;
                        dyj[pmlindex] = d0 * pow(((yoleft - y) / DP), 2);
                        dyj2[pmlindex] = d0 * pow(((yoleft - y - 0.5 * H) / DP), 2);
                    }
                }
    }
    if ((left == -1) && (right >= 0) && (back == -1) && (forward >= 0) && (up == -1) && (down >= 0))
    {
        for (iz = 0; iz < nzt; iz++)
            for (iy = 0; iy < nyt; iy++)
                for (ix = 0; ix < nxt; ix++)
                {
                    x = ix * H;
                    y = iy * H;
                    z = iz * H;
                    int pmlindex = iz * nxt * nyt + iy * nxt + ix;
                    if (x >= 0 && x < xoleft)
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        dxi[pmlindex] = d0 * pow(((xoleft - x) / DP), 2);
                        dxi2[pmlindex] = d0 * pow(((xoleft - x - 0.5 * H) / DP), 2);
                    }
                    if ((x >= 0 && x < nxt * H) && (y >= 0 && y < yoleft) && (z >= 0 && z < nzt * H))
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        // d0=3.0*v0*(8.0/15.0-3.0/100.0*NP+NP*NP/1500.0)/H;
                        dyj[pmlindex] = d0 * pow(((yoleft - y) / DP), 2);
                        dyj2[pmlindex] = d0 * pow(((yoleft - y - 0.5 * H) / DP), 2);
                    }
                    if ((x >= 0 && x < nxt * H) && (y >= 0 && y < nyt * H) && (z >= zoright && z < nzt * H))
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        dzk[pmlindex] = d0 * pow(((z - zoright) / DP), 2);
                        dzk2[pmlindex] = d0 * pow(((z + 0.5 * H - zoright) / DP), 2);
                    }
                }
    }
    if ((left == -1) && (right >= 0) && (back == -1) && (forward >= 0) && (up >= 0) && (down == -1))
    {
        for (iz = 0; iz < nzt; iz++)
            for (iy = 0; iy < nyt; iy++)
                for (ix = 0; ix < nxt; ix++)
                {
                    x = ix * H;
                    y = iy * H;
                    z = iz * H;
                    int pmlindex = iz * nxt * nyt + iy * nxt + ix;
                    if (x >= 0 && x < xoleft)
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        dxi[pmlindex] = d0 * pow(((xoleft - x) / DP), 2);
                        dxi2[pmlindex] = d0 * pow(((xoleft - x - 0.5 * H) / DP), 2);
                    }
                    if ((x >= 0 && x < nxt * H) && (y >= 0 && y < yoleft) && (z >= 0 && z < nzt * H))
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        // d0=3.0*v0*(8.0/15.0-3.0/100.0*NP+NP*NP/1500.0)/H;
                        dyj[pmlindex] = d0 * pow(((yoleft - y) / DP), 2);
                        dyj2[pmlindex] = d0 * pow(((yoleft - y - 0.5 * H) / DP), 2);
                    }
                    if ((x >= 0 && x < nxt * H) && (y >= 0 && y < nyt * H) && (z >= 0 && z < zoleft))
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        // d0=3.0*v0*(8.0/15.0-3.0/100.0*NP+NP*NP/1500.0)/H;
                        dzk[pmlindex] = d0 * pow(((zoleft - z) / DP), 2);
                        dzk2[pmlindex] = d0 * pow(((zoleft - z - 0.5 * H) / DP), 2);
                    }
                }
    }
    //==================================================================
    if ((left == -1) && (right >= 0) && (back >= 0) && (forward == -1) && (up >= 0) && (down >= 0))
    {
        for (iz = 0; iz < nzt; iz++)
            for (iy = 0; iy < nyt; iy++)
                for (ix = 0; ix < nxt; ix++)
                {
                    x = ix * H;
                    y = iy * H;
                    z = iz * H;
                    int pmlindex = iz * nxt * nyt + iy * nxt + ix;
                    if (x >= 0 && x < xoleft)
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        dxi[pmlindex] = d0 * pow(((xoleft - x) / DP), 2);
                        dxi2[pmlindex] = d0 * pow(((xoleft - x - 0.5 * H) / DP), 2);
                    }
                    if ((x >= 0 && x < nxt * H) && (y >= yoright && y < nyt * H) && (z >= 0 && z < nzt * H))
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        dyj[pmlindex] = d0 * pow(((y - yoright) / DP), 2);
                        dyj2[pmlindex] = d0 * pow(((y + 0.5 * H - yoright) / DP), 2);
                    }
                }
    }
    if ((left == -1) && (right >= 0) && (back >= 0) && (forward == -1) && (up == -1) && (down >= 0))
    {
        for (iz = 0; iz < nzt; iz++)
            for (iy = 0; iy < nyt; iy++)
                for (ix = 0; ix < nxt; ix++)
                {
                    x = ix * H;
                    y = iy * H;
                    z = iz * H;
                    int pmlindex = iz * nxt * nyt + iy * nxt + ix;
                    if (x >= 0 && x < xoleft)
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        dxi[pmlindex] = d0 * pow(((xoleft - x) / DP), 2);
                        dxi2[pmlindex] = d0 * pow(((xoleft - x - 0.5 * H) / DP), 2);
                    }
                    if ((x >= 0 && x < nxt * H) && (y >= yoright && y < nyt * H) && (z >= 0 && z < nzt * H))
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        dyj[pmlindex] = d0 * pow(((y - yoright) / DP), 2);
                        dyj2[pmlindex] = d0 * pow(((y + 0.5 * H - yoright) / DP), 2);
                    }
                    if ((x >= 0 && x < nxt * H) && (y >= 0 && y < nyt * H) && (z >= zoright && z < nzt * H))
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        dzk[pmlindex] = d0 * pow(((z - zoright) / DP), 2);
                        dzk2[pmlindex] = d0 * pow(((z + 0.5 * H - zoright) / DP), 2);
                    }
                }
    }
    if ((left == -1) && (right >= 0) && (back >= 0) && (forward == -1) && (up >= 0) && (down == -1))
    {
        for (iz = 0; iz < nzt; iz++)
            for (iy = 0; iy < nyt; iy++)
                for (ix = 0; ix < nxt; ix++)
                {
                    x = ix * H;
                    y = iy * H;
                    z = iz * H;
                    int pmlindex = iz * nxt * nyt + iy * nxt + ix;
                    if (x >= 0 && x < xoleft)
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        dxi[pmlindex] = d0 * pow(((xoleft - x) / DP), 2);
                        dxi2[pmlindex] = d0 * pow(((xoleft - x - 0.5 * H) / DP), 2);
                    }
                    if ((x >= 0 && x < nxt * H) && (y >= yoright && y < nyt * H) && (z >= 0 && z < nzt * H))
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        dyj[pmlindex] = d0 * pow(((y - yoright) / DP), 2);
                        dyj2[pmlindex] = d0 * pow(((y + 0.5 * H - yoright) / DP), 2);
                    }
                    if ((x >= 0 && x < nxt * H) && (y >= 0 && y < nyt * H) && (z >= 0 && z < zoleft))
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        // d0=3.0*v0*(8.0/15.0-3.0/100.0*NP+NP*NP/1500.0)/H;
                        dzk[pmlindex] = d0 * pow(((zoleft - z) / DP), 2);
                        dzk2[pmlindex] = d0 * pow(((zoleft - z - 0.5 * H) / DP), 2);
                    }
                }
    }
    // 检查右边界
    if ((left >= 0) && (right == -1) && (back >= 0) && (forward >= 0) && (up >= 0) && (down >= 0))
    {
        for (iz = 0; iz < nzt; iz++)
            for (iy = 0; iy < nyt; iy++)
                for (ix = 0; ix < nxt; ix++)
                {
                    x = ix * H;
                    y = iy * H;
                    z = iz * H;
                    int pmlindex = iz * nxt * nyt + iy * nxt + ix;
                    if (x >= xoright && x < nxt * H)
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        dxi[pmlindex] = d0 * pow(((x - xoright) / DP), 2);
                        dxi2[pmlindex] = d0 * pow(((x + 0.5 * H - xoright) / DP), 2);
                    }
                }
    }
    if ((left >= 0) && (right == -1) && (back >= 0) && (forward >= 0) && (up == -1) && (down >= 0))
    {
        for (iz = 0; iz < nzt; iz++)
            for (iy = 0; iy < nyt; iy++)
                for (ix = 0; ix < nxt; ix++)
                {
                    x = ix * H;
                    y = iy * H;
                    z = iz * H;
                    int pmlindex = iz * nxt * nyt + iy * nxt + ix;
                    if (x >= xoright && x < nxt * H)
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        dxi[pmlindex] = d0 * pow(((x - xoright) / DP), 2);
                        dxi2[pmlindex] = d0 * pow(((x + 0.5 * H - xoright) / DP), 2);
                    }
                    if ((x >= 0 && x < nxt * H) && (y >= 0 && y < nyt * H) && (z >= zoright && z < nzt * H))
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        dzk[pmlindex] = d0 * pow(((z - zoright) / DP), 2);
                        dzk2[pmlindex] = d0 * pow(((z + 0.5 * H - zoright) / DP), 2);
                    }
                }
    }
    if ((left >= 0) && (right == -1) && (back >= 0) && (forward >= 0) && (up >= 0) && (down == -1))
    {
        for (iz = 0; iz < nzt; iz++)
            for (iy = 0; iy < nyt; iy++)
                for (ix = 0; ix < nxt; ix++)
                {
                    x = ix * H;
                    y = iy * H;
                    z = iz * H;
                    int pmlindex = iz * nxt * nyt + iy * nxt + ix;
                    if (x >= xoright && x < nxt * H)
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        dxi[pmlindex] = d0 * pow(((x - xoright) / DP), 2);
                        dxi2[pmlindex] = d0 * pow(((x + 0.5 * H - xoright) / DP), 2);
                    }
                    if ((x >= 0 && x < nxt * H) && (y >= 0 && y < nyt * H) && (z >= 0 && z < zoleft))
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        // d0=3.0*v0*(8.0/15.0-3.0/100.0*NP+NP*NP/1500.0)/H;
                        dzk[pmlindex] = d0 * pow(((zoleft - z) / DP), 2);
                        dzk2[pmlindex] = d0 * pow(((zoleft - z - 0.5 * H) / DP), 2);
                    }
                }
    }
    //======================================================
    if ((left >= 0) && (right == -1) && (back == -1) && (forward >= 0) && (up >= 0) && (down >= 0))
    {
        for (iz = 0; iz < nzt; iz++)
            for (iy = 0; iy < nyt; iy++)
                for (ix = 0; ix < nxt; ix++)
                {
                    x = ix * H;
                    y = iy * H;
                    z = iz * H;
                    int pmlindex = iz * nxt * nyt + iy * nxt + ix;
                    if (x >= xoright && x < nxt * H)
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        dxi[pmlindex] = d0 * pow(((x - xoright) / DP), 2);
                        dxi2[pmlindex] = d0 * pow(((x + 0.5 * H - xoright) / DP), 2);
                    }
                    if ((x >= 0 && x < nxt * H) && (y >= 0 && y < yoleft) && (z >= 0 && z < nzt * H))
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        // d0=3.0*v0*(8.0/15.0-3.0/100.0*NP+NP*NP/1500.0)/H;
                        dyj[pmlindex] = d0 * pow(((yoleft - y) / DP), 2);
                        dyj2[pmlindex] = d0 * pow(((yoleft - y - 0.5 * H) / DP), 2);
                    }
                }
    }
    if ((left >= 0) && (right == -1) && (back == -1) && (forward >= 0) && (up == -1) && (down >= 0))
    {
        for (iz = 0; iz < nzt; iz++)
            for (iy = 0; iy < nyt; iy++)
                for (ix = 0; ix < nxt; ix++)
                {
                    x = ix * H;
                    y = iy * H;
                    z = iz * H;
                    int pmlindex = iz * nxt * nyt + iy * nxt + ix;
                    if (x >= xoright && x < nxt * H)
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        dxi[pmlindex] = d0 * pow(((x - xoright) / DP), 2);
                        dxi2[pmlindex] = d0 * pow(((x + 0.5 * H - xoright) / DP), 2);
                    }
                    if ((x >= 0 && x < nxt * H) && (y >= 0 && y < yoleft) && (z >= 0 && z < nzt * H))
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        // d0=3.0*v0*(8.0/15.0-3.0/100.0*NP+NP*NP/1500.0)/H;
                        dyj[pmlindex] = d0 * pow(((yoleft - y) / DP), 2);
                        dyj2[pmlindex] = d0 * pow(((yoleft - y - 0.5 * H) / DP), 2);
                    }
                    if ((x >= 0 && x < nxt * H) && (y >= 0 && y < nyt * H) && (z >= zoright && z < nzt * H))
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        dzk[pmlindex] = d0 * pow(((z - zoright) / DP), 2);
                        dzk2[pmlindex] = d0 * pow(((z + 0.5 * H - zoright) / DP), 2);
                    }
                }
    }
    if ((left >= 0) && (right == -1) && (back == -1) && (forward >= 0) && (up >= 0) && (down == -1))
    {
        for (iz = 0; iz < nzt; iz++)
            for (iy = 0; iy < nyt; iy++)
                for (ix = 0; ix < nxt; ix++)
                {
                    x = ix * H;
                    y = iy * H;
                    z = iz * H;
                    int pmlindex = iz * nxt * nyt + iy * nxt + ix;
                    if (x >= xoright && x < nxt * H)
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        dxi[pmlindex] = d0 * pow(((x - xoright) / DP), 2);
                        dxi2[pmlindex] = d0 * pow(((x + 0.5 * H - xoright) / DP), 2);
                    }
                    if ((x >= 0 && x < nxt * H) && (y >= 0 && y < yoleft) && (z >= 0 && z < nzt * H))
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        // d0=3.0*v0*(8.0/15.0-3.0/100.0*NP+NP*NP/1500.0)/H;
                        dyj[pmlindex] = d0 * pow(((yoleft - y) / DP), 2);
                        dyj2[pmlindex] = d0 * pow(((yoleft - y - 0.5 * H) / DP), 2);
                    }
                    if ((x >= 0 && x < nxt * H) && (y >= 0 && y < nyt * H) && (z >= 0 && z < zoleft))
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        // d0=3.0*v0*(8.0/15.0-3.0/100.0*NP+NP*NP/1500.0)/H;
                        dzk[pmlindex] = d0 * pow(((zoleft - z) / DP), 2);
                        dzk2[pmlindex] = d0 * pow(((zoleft - z - 0.5 * H) / DP), 2);
                    }
                }
    }
    //===================================================
    if ((left >= 0) && (right == -1) && (back >= 0) && (forward == -1) && (up >= 0) && (down >= 0))
    {
        for (iz = 0; iz < nzt; iz++)
            for (iy = 0; iy < nyt; iy++)
                for (ix = 0; ix < nxt; ix++)
                {
                    x = ix * H;
                    y = iy * H;
                    z = iz * H;
                    int pmlindex = iz * nxt * nyt + iy * nxt + ix;
                    if (x >= xoright && x < nxt * H)
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        dxi[pmlindex] = d0 * pow(((x - xoright) / DP), 2);
                        dxi2[pmlindex] = d0 * pow(((x + 0.5 * H - xoright) / DP), 2);
                    }
                    if ((x >= 0 && x < nxt * H) && (y >= yoright && y < nyt * H) && (z >= 0 && z < nzt * H))
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        dyj[pmlindex] = d0 * pow(((y - yoright) / DP), 2);
                        dyj2[pmlindex] = d0 * pow(((y + 0.5 * H - yoright) / DP), 2);
                    }
                }
    }
    if ((left >= 0) && (right == -1) && (back >= 0) && (forward == -1) && (up == -1) && (down >= 0))
    {
        for (iz = 0; iz < nzt; iz++)
            for (iy = 0; iy < nyt; iy++)
                for (ix = 0; ix < nxt; ix++)
                {
                    x = ix * H;
                    y = iy * H;
                    z = iz * H;
                    int pmlindex = iz * nxt * nyt + iy * nxt + ix;
                    if (x >= xoright && x < nxt * H)
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        dxi[pmlindex] = d0 * pow(((x - xoright) / DP), 2);
                        dxi2[pmlindex] = d0 * pow(((x + 0.5 * H - xoright) / DP), 2);
                    }
                    if ((x >= 0 && x < nxt * H) && (y >= yoright && y < nyt * H) && (z >= 0 && z < nzt * H))
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        dyj[pmlindex] = d0 * pow(((y - yoright) / DP), 2);
                        dyj2[pmlindex] = d0 * pow(((y + 0.5 * H - yoright) / DP), 2);
                    }
                    if ((x >= 0 && x < nxt * H) && (y >= 0 && y < nyt * H) && (z >= zoright && z < nzt * H))
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        dzk[pmlindex] = d0 * pow(((z - zoright) / DP), 2);
                        dzk2[pmlindex] = d0 * pow(((z + 0.5 * H - zoright) / DP), 2);
                    }
                }
    }
    if ((left >= 0) && (right == -1) && (back >= 0) && (forward == -1) && (up >= 0) && (down == -1))
    {
        for (iz = 0; iz < nzt; iz++)
            for (iy = 0; iy < nyt; iy++)
                for (ix = 0; ix < nxt; ix++)
                {
                    x = ix * H;
                    y = iy * H;
                    z = iz * H;
                    int pmlindex = iz * nxt * nyt + iy * nxt + ix;
                    if (x >= xoright && x < nxt * H)
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        dxi[pmlindex] = d0 * pow(((x - xoright) / DP), 2);
                        dxi2[pmlindex] = d0 * pow(((x + 0.5 * H - xoright) / DP), 2);
                    }
                    if ((x >= 0 && x < nxt * H) && (y >= yoright && y < nyt * H) && (z >= 0 && z < nzt * H))
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        dyj[pmlindex] = d0 * pow(((y - yoright) / DP), 2);
                        dyj2[pmlindex] = d0 * pow(((y + 0.5 * H - yoright) / DP), 2);
                    }
                    if ((x >= 0 && x < nxt * H) && (y >= 0 && y < nyt * H) && (z >= 0 && z < zoleft))
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        // d0=3.0*v0*(8.0/15.0-3.0/100.0*NP+NP*NP/1500.0)/H;
                        dzk[pmlindex] = d0 * pow(((zoleft - z) / DP), 2);
                        dzk2[pmlindex] = d0 * pow(((zoleft - z - 0.5 * H) / DP), 2);
                    }
                }
    }
    // 后
    if ((left >= 0) && (right >= 0) && (back == -1) && (forward >= 0) && (up >= 0) && (down >= 0))
    {
        for (iz = 0; iz < nzt; iz++)
            for (iy = 0; iy < nyt; iy++)
                for (ix = 0; ix < nxt; ix++)
                {
                    x = ix * H;
                    y = iy * H;
                    z = iz * H;
                    int pmlindex = iz * nxt * nyt + iy * nxt + ix;
                    if ((x >= 0 && x < nxt * H) && (y >= 0 && y < yoleft) && (z >= 0 && z < nzt * H))
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        // d0=3.0*v0*(8.0/15.0-3.0/100.0*NP+NP*NP/1500.0)/H;
                        dyj[pmlindex] = d0 * pow(((yoleft - y) / DP), 2);
                        dyj2[pmlindex] = d0 * pow(((yoleft - y - 0.5 * H) / DP), 2);
                    }
                }
    }
    if ((left >= 0) && (right >= 0) && (back == -1) && (forward >= 0) && (up == -1) && (down >= 0))
    {
        for (iz = 0; iz < nzt; iz++)
            for (iy = 0; iy < nyt; iy++)
                for (ix = 0; ix < nxt; ix++)
                {
                    x = ix * H;
                    y = iy * H;
                    z = iz * H;
                    int pmlindex = iz * nxt * nyt + iy * nxt + ix;
                    if ((x >= 0 && x < nxt * H) && (y >= 0 && y < yoleft) && (z >= 0 && z < nzt * H))
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        // d0=3.0*v0*(8.0/15.0-3.0/100.0*NP+NP*NP/1500.0)/H;
                        dyj[pmlindex] = d0 * pow(((yoleft - y) / DP), 2);
                        dyj2[pmlindex] = d0 * pow(((yoleft - y - 0.5 * H) / DP), 2);
                    }
                    if ((x >= 0 && x < nxt * H) && (y >= 0 && y < nyt * H) && (z >= zoright && z < nzt * H))
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        dzk[pmlindex] = d0 * pow(((z - zoright) / DP), 2);
                        dzk2[pmlindex] = d0 * pow(((z + 0.5 * H - zoright) / DP), 2);
                    }
                }
    }
    if ((left >= 0) && (right >= 0) && (back == -1) && (forward >= 0) && (up >= 0) && (down == -1))
    {
        for (iz = 0; iz < nzt; iz++)
            for (iy = 0; iy < nyt; iy++)
                for (ix = 0; ix < nxt; ix++)
                {
                    x = ix * H;
                    y = iy * H;
                    z = iz * H;
                    int pmlindex = iz * nxt * nyt + iy * nxt + ix;
                    if ((x >= 0 && x < nxt * H) && (y >= 0 && y < yoleft) && (z >= 0 && z < nzt * H))
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        // d0=3.0*v0*(8.0/15.0-3.0/100.0*NP+NP*NP/1500.0)/H;
                        dyj[pmlindex] = d0 * pow(((yoleft - y) / DP), 2);
                        dyj2[pmlindex] = d0 * pow(((yoleft - y - 0.5 * H) / DP), 2);
                    }
                    if ((x >= 0 && x < nxt * H) && (y >= 0 && y < nyt * H) && (z >= 0 && z < zoleft))
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        // d0=3.0*v0*(8.0/15.0-3.0/100.0*NP+NP*NP/1500.0)/H;
                        dzk[pmlindex] = d0 * pow(((zoleft - z) / DP), 2);
                        dzk2[pmlindex] = d0 * pow(((zoleft - z - 0.5 * H) / DP), 2);
                    }
                }
    }
    // 前
    if ((left >= 0) && (right >= 0) && (back >= 0) && (forward == -1) && (up >= 0) && (down >= 0))
    {
        for (iz = 0; iz < nzt; iz++)
            for (iy = 0; iy < nyt; iy++)
                for (ix = 0; ix < nxt; ix++)
                {
                    x = ix * H;
                    y = iy * H;
                    z = iz * H;
                    int pmlindex = iz * nxt * nyt + iy * nxt + ix;
                    if ((x >= 0 && x < nxt * H) && (y >= yoright && y < nyt * H) && (z >= 0 && z < nzt * H))
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        dyj[pmlindex] = d0 * pow(((y - yoright) / DP), 2);
                        dyj2[pmlindex] = d0 * pow(((y + 0.5 * H - yoright) / DP), 2);
                    }
                }
    }
    if ((left >= 0) && (right >= 0) && (back >= 0) && (forward == -1) && (up == -1) && (down >= 0))
    {
        for (iz = 0; iz < nzt; iz++)
            for (iy = 0; iy < nyt; iy++)
                for (ix = 0; ix < nxt; ix++)
                {
                    x = ix * H;
                    y = iy * H;
                    z = iz * H;
                    int pmlindex = iz * nxt * nyt + iy * nxt + ix;
                    if ((x >= 0 && x < nxt * H) && (y >= yoright && y < nyt * H) && (z >= 0 && z < nzt * H))
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        dyj[pmlindex] = d0 * pow(((y - yoright) / DP), 2);
                        dyj2[pmlindex] = d0 * pow(((y + 0.5 * H - yoright) / DP), 2);
                    }
                    if ((x >= 0 && x < nxt * H) && (y >= 0 && y < nyt * H) && (z >= zoright && z < nzt * H))
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        dzk[pmlindex] = d0 * pow(((z - zoright) / DP), 2);
                        dzk2[pmlindex] = d0 * pow(((z + 0.5 * H - zoright) / DP), 2);
                    }
                }
    }
    if ((left >= 0) && (right >= 0) && (back >= 0) && (forward == -1) && (up >= 0) && (down == -1))
    {
        for (iz = 0; iz < nzt; iz++)
            for (iy = 0; iy < nyt; iy++)
                for (ix = 0; ix < nxt; ix++)
                {
                    x = ix * H;
                    y = iy * H;
                    z = iz * H;
                    int pmlindex = iz * nxt * nyt + iy * nxt + ix;
                    if ((x >= 0 && x < nxt * H) && (y >= yoright && y < nyt * H) && (z >= 0 && z < nzt * H))
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        dyj[pmlindex] = d0 * pow(((y - yoright) / DP), 2);
                        dyj2[pmlindex] = d0 * pow(((y + 0.5 * H - yoright) / DP), 2);
                    }
                    if ((x >= 0 && x < nxt * H) && (y >= 0 && y < nyt * H) && (z >= 0 && z < zoleft))
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        // d0=3.0*v0*(8.0/15.0-3.0/100.0*NP+NP*NP/1500.0)/H;
                        dzk[pmlindex] = d0 * pow(((zoleft - z) / DP), 2);
                        dzk2[pmlindex] = d0 * pow(((zoleft - z - 0.5 * H) / DP), 2);
                    }
                }
    }
    // 上
    if ((left >= 0) && (right >= 0) && (back >= 0) && (forward >= 0) && (up == -1) && (down >= 0))
    {
        for (iz = 0; iz < nzt; iz++)
            for (iy = 0; iy < nyt; iy++)
                for (ix = 0; ix < nxt; ix++)
                {
                    x = ix * H;
                    y = iy * H;
                    z = iz * H;
                    int pmlindex = iz * nxt * nyt + iy * nxt + ix;
                    if ((x >= 0 && x < nxt * H) && (y >= 0 && y < nyt * H) && (z >= zoright && z < nzt * H))
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        dzk[pmlindex] = d0 * pow(((z - zoright) / DP), 2);
                        dzk2[pmlindex] = d0 * pow(((z + 0.5 * H - zoright) / DP), 2);
                    }
                }
    }
    // 下
    if ((left >= 0) && (right >= 0) && (back >= 0) && (forward >= 0) && (up >= 0) && (down == -1))
    {
        for (iz = 0; iz < nzt; iz++)
            for (iy = 0; iy < nyt; iy++)
                for (ix = 0; ix < nxt; ix++)
                {
                    x = ix * H;
                    y = iy * H;
                    z = iz * H;
                    int pmlindex = iz * nxt * nyt + iy * nxt + ix;
                    if ((x >= 0 && x < nxt * H) && (y >= 0 && y < nyt * H) && (z >= 0 && z < zoleft))
                    {
                        v0 = 4000.0f;
                        d0 = 3.0 * v0 * log(1.0 / RC) / (2.0 * DP);
                        // d0=3.0*v0*(8.0/15.0-3.0/100.0*NP+NP*NP/1500.0)/H;
                        dzk[pmlindex] = d0 * pow(((zoleft - z) / DP), 2);
                        dzk2[pmlindex] = d0 * pow(((zoleft - z - 0.5 * H) / DP), 2);
                    }
                }
    }

    // mu lamde参数计算
    for (iz = 0; iz < nzt; iz++)
        for (iy = 0; iy < nyt; iy++)
            for (ix = 0; ix < nxt; ix++)
            {
                if (mu_ext[iz * nxt * nyt + iy * nxt + ix] == 0 || mu_ext[iz * nxt * nyt + iy * nxt + ix + 1] == 0 || mu_ext[(iz + 1) * nxt * nyt + iy * nxt + ix] == 0 || mu_ext[(iz + 1) * nxt * nyt + iy * nxt + ix + 1] == 0)
                    muxz[iz * nxt * nyt + iy * nxt + ix] = 0.0;
                else
                    muxz[iz * nxt * nyt + iy * nxt + ix] = 1 / (0.25 * (1 / mu_ext[iz * nxt * nyt + iy * nxt + ix] + 1 / mu_ext[iz * nxt * nyt + iy * nxt + ix + 1] + 1 / mu_ext[(iz + 1) * nxt * nyt + iy * nxt + ix] + 1 / mu_ext[(iz + 1) * nxt * nyt + iy * nxt + ix + 1]));
                if (mu_ext[iz * nxt * nyt + iy * nxt + ix] == 0 || mu_ext[iz * nxt * nyt + (iy + 1) * nxt + ix] == 0 || mu_ext[(iz + 1) * nxt * nyt + iy * nxt + ix] == 0 || mu_ext[(iz + 1) * nxt * nyt + (iy + 1) * nxt + ix] == 0)
                    muyz[iz * nxt * nyt + iy * nxt + ix] = 0.0;
                else
                    muyz[iz * nxt * nyt + iy * nxt + ix] = 1 / (0.25 * (1 / mu_ext[iz * nxt * nyt + iy * nxt + ix] + 1 / mu_ext[iz * nxt * nyt + (iy + 1) * nxt + ix] + 1 / mu_ext[(iz + 1) * nxt * nyt + iy * nxt + ix] + 1 / mu_ext[(iz + 1) * nxt * nyt + (iy + 1) * nxt + ix]));
                if (mu_ext[iz * nxt * nyt + iy * nxt + ix] == 0 || mu_ext[iz * nxt * nyt + iy * nxt + ix + 1] == 0 || mu_ext[iz * nxt * nyt + (iy + 1) * nxt + ix] == 0 || mu_ext[iz * nxt * nyt + (iy + 1) * nxt + ix + 1] == 0)
                    muxy[iz * nxt * nyt + iy * nxt + ix] = 0.0;
                else
                    muxy[iz * nxt * nyt + iy * nxt + ix] = 1 / (0.25 * (1 / mu_ext[iz * nxt * nyt + iy * nxt + ix] + 1 / mu_ext[iz * nxt * nyt + iy * nxt + ix + 1] + 1 / mu_ext[iz * nxt * nyt + (iy + 1) * nxt + ix] + 1 / mu_ext[iz * nxt * nyt + (iy + 1) * nxt + ix + 1]));
                edxi2[iz * nxt * nyt + iy * nxt + ix] = exp(-(dxi2[iz * nxt * nyt + iy * nxt + ix]) * DT);
                edxi[iz * nxt * nyt + iy * nxt + ix] = exp(-(dxi[iz * nxt * nyt + iy * nxt + ix]) * DT);
                edyj2[iz * nxt * nyt + iy * nxt + ix] = exp(-(dyj2[iz * nxt * nyt + iy * nxt + ix]) * DT);
                edyj[iz * nxt * nyt + iy * nxt + ix] = exp(-(dyj[iz * nxt * nyt + iy * nxt + ix]) * DT);
                edzk2[iz * nxt * nyt + iy * nxt + ix] = exp(-(dzk2[iz * nxt * nyt + iy * nxt + ix]) * DT);
                edzk[iz * nxt * nyt + iy * nxt + ix] = exp(-(dzk[iz * nxt * nyt + iy * nxt + ix]) * DT);
            }
    // 计算的参数
    vx = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    vy = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    vz = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    vwx = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    vwy = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    vwz = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    vwx2 = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    vwy2 = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    vwz2 = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    txx = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    tyy = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    tzz = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    txy = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    txz = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    tyz = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    ss = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    memset(vx, 0, nzt * nyt * nxt * sizeof(float));
    memset(vy, 0, nzt * nyt * nxt * sizeof(float));
    memset(vz, 0, nzt * nyt * nxt * sizeof(float));
    memset(vwx, 0, nzt * nyt * nxt * sizeof(float));
    memset(vwy, 0, nzt * nyt * nxt * sizeof(float));
    memset(vwz, 0, nzt * nyt * nxt * sizeof(float));
    memset(vwx2, 0, nzt * nyt * nxt * sizeof(float));
    memset(vwy2, 0, nzt * nyt * nxt * sizeof(float));
    memset(vwz2, 0, nzt * nyt * nxt * sizeof(float));
    memset(txx, 0, nzt * nyt * nxt * sizeof(float));
    memset(tyy, 0, nzt * nyt * nxt * sizeof(float));
    memset(tzz, 0, nzt * nyt * nxt * sizeof(float));
    memset(txy, 0, nzt * nyt * nxt * sizeof(float));
    memset(txz, 0, nzt * nyt * nxt * sizeof(float));
    memset(tyz, 0, nzt * nyt * nxt * sizeof(float));
    memset(ss, 0, nzt * nyt * nxt * sizeof(float));
    pmlxSxx = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    pmlySxy = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    pmlzSxz = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    pmlxSxy = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    pmlySyy = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    pmlzSyz = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    pmlxSxz = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    pmlySyz = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    pmlzSzz = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    pmlxss = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    pmlyss = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    pmlzss = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    memset(pmlxSxx, 0, nzt * nyt * nxt * sizeof(float));
    memset(pmlySxy, 0, nzt * nyt * nxt * sizeof(float));
    memset(pmlzSxz, 0, nzt * nyt * nxt * sizeof(float));
    memset(pmlxSxy, 0, nzt * nyt * nxt * sizeof(float));
    memset(pmlySyy, 0, nzt * nyt * nxt * sizeof(float));
    memset(pmlzSyz, 0, nzt * nyt * nxt * sizeof(float));
    memset(pmlxSxz, 0, nzt * nyt * nxt * sizeof(float));
    memset(pmlySyz, 0, nzt * nyt * nxt * sizeof(float));
    memset(pmlzSzz, 0, nzt * nyt * nxt * sizeof(float));
    memset(pmlxss, 0, nzt * nyt * nxt * sizeof(float));
    memset(pmlyss, 0, nzt * nyt * nxt * sizeof(float));
    memset(pmlzss, 0, nzt * nyt * nxt * sizeof(float));
    DxSxxPre = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    DySxyPre = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    DzSxzPre = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    DxSxyPre = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    DySyyPre = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    DzSyzPre = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    DxSxzPre = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    DySyzPre = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    DzSzzPre = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    DxssPre = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    DyssPre = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    DzssPre = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    memset(DxSxxPre, 0, nzt * nyt * nxt * sizeof(float));
    memset(DySxyPre, 0, nzt * nyt * nxt * sizeof(float));
    memset(DzSxzPre, 0, nzt * nyt * nxt * sizeof(float));
    memset(DxSxyPre, 0, nzt * nyt * nxt * sizeof(float));
    memset(DySyyPre, 0, nzt * nyt * nxt * sizeof(float));
    memset(DzSyzPre, 0, nzt * nyt * nxt * sizeof(float));
    memset(DxSxzPre, 0, nzt * nyt * nxt * sizeof(float));
    memset(DySyzPre, 0, nzt * nyt * nxt * sizeof(float));
    memset(DzSzzPre, 0, nzt * nyt * nxt * sizeof(float));
    memset(DxssPre, 0, nzt * nyt * nxt * sizeof(float));
    memset(DyssPre, 0, nzt * nyt * nxt * sizeof(float));
    memset(DzssPre, 0, nzt * nyt * nxt * sizeof(float));
    DxVxPre = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    DyVyPre = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    DzVzPre = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    DyVxPre = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    DxVyPre = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    DzVxPre = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    DxVzPre = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    DzVyPre = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    DyVzPre = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    DxvwxPre = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    DyvwyPre = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    DzvwzPre = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    memset(DxVxPre, 0, nzt * nyt * nxt * sizeof(float));
    memset(DyVyPre, 0, nzt * nyt * nxt * sizeof(float));
    memset(DzVzPre, 0, nzt * nyt * nxt * sizeof(float));
    memset(DyVxPre, 0, nzt * nyt * nxt * sizeof(float));
    memset(DxVyPre, 0, nzt * nyt * nxt * sizeof(float));
    memset(DzVxPre, 0, nzt * nyt * nxt * sizeof(float));
    memset(DxVzPre, 0, nzt * nyt * nxt * sizeof(float));
    memset(DzVyPre, 0, nzt * nyt * nxt * sizeof(float));
    memset(DyVzPre, 0, nzt * nyt * nxt * sizeof(float));
    memset(DxvwxPre, 0, nzt * nyt * nxt * sizeof(float));
    memset(DyvwyPre, 0, nzt * nyt * nxt * sizeof(float));
    memset(DzvwzPre, 0, nzt * nyt * nxt * sizeof(float));
    pmlxVx = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    pmlyVy = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    pmlzVz = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    pmlzVx = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    pmlxVz = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    pmlyVx = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    pmlxVy = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    pmlzVy = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    pmlyVz = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    pmlxVwx = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    pmlyVwy = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    pmlzVwz = (float *)malloc(nzt * nyt * nxt * sizeof(float));
    memset(pmlxVx, 0, nzt * nyt * nxt * sizeof(float));
    memset(pmlyVy, 0, nzt * nyt * nxt * sizeof(float));
    memset(pmlzVz, 0, nzt * nyt * nxt * sizeof(float));
    memset(pmlzVx, 0, nzt * nyt * nxt * sizeof(float));
    memset(pmlxVz, 0, nzt * nyt * nxt * sizeof(float));
    memset(pmlyVx, 0, nzt * nyt * nxt * sizeof(float));
    memset(pmlxVy, 0, nzt * nyt * nxt * sizeof(float));
    memset(pmlzVy, 0, nzt * nyt * nxt * sizeof(float));
    memset(pmlyVz, 0, nzt * nyt * nxt * sizeof(float));
    memset(pmlxVwx, 0, nzt * nyt * nxt * sizeof(float));
    memset(pmlyVwy, 0, nzt * nyt * nxt * sizeof(float));
    memset(pmlzVwz, 0, nzt * nyt * nxt * sizeof(float));
    // 存放打包的数据
    float *vxSave2X, *vySave2Y, *vzSave2Z, *vwxSave2X, *vwySave2Y, *vwzSave2Z;
    vxSave2X = (float *)malloc(sizeof(float *) * nyt * nzt);
    vySave2Y = (float *)malloc(sizeof(float *) * nxt * nzt);
    vzSave2Z = (float *)malloc(sizeof(float *) * nxt * nyt);
    vwxSave2X = (float *)malloc(sizeof(float *) * nyt * nzt);
    vwySave2Y = (float *)malloc(sizeof(float *) * nxt * nzt);
    vwzSave2Z = (float *)malloc(sizeof(float *) * nxt * nyt);
    float *vySaveX, *vzSaveX, *vxSaveY, *vzSaveY, *vxSaveZ, *vySaveZ;
    vySaveX = (float *)malloc(sizeof(float *) * nyt * nzt);
    vzSaveX = (float *)malloc(sizeof(float *) * nyt * nzt);
    vxSaveY = (float *)malloc(sizeof(float *) * nxt * nzt);
    vzSaveY = (float *)malloc(sizeof(float *) * nxt * nzt);
    vxSaveZ = (float *)malloc(sizeof(float *) * nxt * nyt);
    vySaveZ = (float *)malloc(sizeof(float *) * nxt * nyt);
    float *txxSaveX = (float *)malloc(sizeof(float *) * nyt * nzt);
    float *ssSaveX = (float *)malloc(sizeof(float *) * nyt * nzt);
    float *txySave2X = (float *)malloc(sizeof(float *) * nyt * nzt);
    float *txzSave2X = (float *)malloc(sizeof(float *) * nyt * nzt);
    float *tyySaveY = (float *)malloc(sizeof(float *) * nxt * nzt);
    float *ssSaveY = (float *)malloc(sizeof(float *) * nxt * nzt);
    float *tyzSave2Y = (float *)malloc(sizeof(float *) * nxt * nzt);
    float *txySave2Y = (float *)malloc(sizeof(float *) * nxt * nzt);
    float *tzzSaveZ = (float *)malloc(sizeof(float *) * nxt * nyt);
    float *ssSaveZ = (float *)malloc(sizeof(float *) * nxt * nyt);
    float *txzSave2Z = (float *)malloc(sizeof(float *) * nxt * nyt);
    float *tyzSave2Z = (float *)malloc(sizeof(float *) * nxt * nyt);
    memset(vxSave2X, 0, nyt * nzt * sizeof(float));
    memset(vySave2Y, 0, nxt * nzt * sizeof(float));
    memset(vzSave2Z, 0, nxt * nyt * sizeof(float));
    memset(vySaveX, 0, nyt * nzt * sizeof(float));
    memset(vzSaveX, 0, nyt * nzt * sizeof(float));
    memset(vxSaveY, 0, nxt * nzt * sizeof(float));
    memset(vzSaveY, 0, nxt * nzt * sizeof(float));
    memset(vxSaveZ, 0, nxt * nyt * sizeof(float));
    memset(vySaveZ, 0, nxt * nyt * sizeof(float));
    memset(txxSaveX, 0, nyt * nzt * sizeof(float));
    memset(ssSaveX, 0, nyt * nzt * sizeof(float));
    memset(txySave2X, 0, nyt * nzt * sizeof(float));
    memset(txzSave2X, 0, nyt * nzt * sizeof(float));
    memset(tyySaveY, 0, nxt * nzt * sizeof(float));
    memset(ssSaveY, 0, nxt * nzt * sizeof(float));
    memset(tyzSave2Y, 0, nxt * nzt * sizeof(float));
    memset(txySave2Y, 0, nxt * nzt * sizeof(float));
    memset(tzzSaveZ, 0, nxt * nyt * sizeof(float));
    memset(ssSaveZ, 0, nxt * nyt * sizeof(float));
    memset(txzSave2Z, 0, nxt * nyt * sizeof(float));
    memset(tyzSave2Z, 0, nxt * nyt * sizeof(float));
    // 解包数据
    float *vxRecv2X = (float *)malloc(sizeof(float *) * nyt * nzt);
    float *vwxRecv2X = (float *)malloc(sizeof(float *) * nyt * nzt);
    float *vyRecv2Y = (float *)malloc(sizeof(float *) * nxt * nzt);
    float *vwyRecv2Y = (float *)malloc(sizeof(float *) * nxt * nzt);
    float *vzRecv2Z = (float *)malloc(sizeof(float *) * nxt * nyt);
    float *vwzRecv2Z = (float *)malloc(sizeof(float *) * nxt * nyt);
    float *vyRecvX = (float *)malloc(sizeof(float *) * nyt * nzt);
    float *vzRecvX = (float *)malloc(sizeof(float *) * nyt * nzt);
    float *vxRecvY = (float *)malloc(sizeof(float *) * nxt * nzt);
    float *vzRecvY = (float *)malloc(sizeof(float *) * nxt * nzt);
    float *vxRecvZ = (float *)malloc(sizeof(float *) * nxt * nyt);
    float *vyRecvZ = (float *)malloc(sizeof(float *) * nxt * nyt);
    float *txxRecvX = (float *)malloc(sizeof(float *) * nyt * nzt);
    float *ssRecvX = (float *)malloc(sizeof(float *) * nyt * nzt);
    float *txyRecv2X = (float *)malloc(sizeof(float *) * nyt * nzt);
    float *txzRecv2X = (float *)malloc(sizeof(float *) * nyt * nzt);
    float *tyyRecvY = (float *)malloc(sizeof(float *) * nxt * nzt);
    float *ssRecvY = (float *)malloc(sizeof(float *) * nxt * nzt);
    float *tyzRecv2Y = (float *)malloc(sizeof(float *) * nxt * nzt);
    float *txyRecv2Y = (float *)malloc(sizeof(float *) * nxt * nzt);
    float *txzRecv2Z = (float *)malloc(sizeof(float *) * nxt * nyt);
    float *tyzRecv2Z = (float *)malloc(sizeof(float *) * nxt * nyt);
    float *tzzRecvZ = (float *)malloc(sizeof(float *) * nxt * nyt);
    float *ssRecvZ = (float *)malloc(sizeof(float *) * nxt * nyt);
    memset(vxRecv2X, 0, nyt * nzt * sizeof(float));
    memset(vwxRecv2X, 0, nyt * nzt * sizeof(float));
    memset(vyRecv2Y, 0, nxt * nzt * sizeof(float));
    memset(vwyRecv2Y, 0, nxt * nzt * sizeof(float));
    memset(vzRecv2Z, 0, nxt * nyt * sizeof(float));
    memset(vwzRecv2Z, 0, nxt * nyt * sizeof(float));
    memset(vyRecvX, 0, nyt * nzt * sizeof(float));
    memset(vzRecvX, 0, nyt * nzt * sizeof(float));
    memset(vxRecvY, 0, nxt * nzt * sizeof(float));
    memset(vzRecvY, 0, nxt * nzt * sizeof(float));
    memset(vxRecvZ, 0, nxt * nyt * sizeof(float));
    memset(vyRecvZ, 0, nxt * nyt * sizeof(float));
    memset(txxRecvX, 0, nyt * nzt * sizeof(float));
    memset(ssRecvX, 0, nyt * nzt * sizeof(float));
    memset(txyRecv2X, 0, nyt * nzt * sizeof(float));
    memset(txzRecv2X, 0, nyt * nzt * sizeof(float));
    memset(tyyRecvY, 0, nxt * nzt * sizeof(float));
    memset(ssRecvY, 0, nxt * nzt * sizeof(float));
    memset(tyzRecv2Y, 0, nxt * nzt * sizeof(float));
    memset(txyRecv2Y, 0, nxt * nzt * sizeof(float));
    memset(txzRecv2Z, 0, nxt * nyt * sizeof(float));
    memset(tyzRecv2Z, 0, nxt * nyt * sizeof(float));
    memset(tzzRecvZ, 0, nxt * nyt * sizeof(float));
    memset(ssRecvZ, 0, nxt * nyt * sizeof(float));
    // 控制网格频散
    if (Vsmin / (F0 * H) < 15)
        printf("空间步长太大, 可能引起明显的网格频散\n");
    // 从核初始化
    athread_init();
    // 检查稳定性条件
    best_dt = 6.0 * H / (7.0 * sqrt(2.0) * Vpmax);
    if (DT >= best_dt)
        printf("时间步长过大，应该小于 %f\n", best_dt);
    clock_t start, finish;
    start = clock();
    int nnn = nzt;
    sis_x = space2d(nnn, NT);
    sis_y = space2d(nnn, NT);
    sis_z = space2d(nnn, NT);
    sis_x2 = space2d(nnn, NT);
    sis_x3 = space2d(nnn, NT);
    sis_vx = space2d(nnn, NT);
    txx3d = space3d(nzt, nyt, nxt);
    int SourcePro;
    for (it = 0; it < NT; it++)
    {
        SourcePro = PX * PY * (z0pro - 1) + PX * (y0pro - 1) + (x0pro - 1);
        tt = it * DT;
        if (it % 50 == 0 && myid == 1)
            printf("it=%d\n", it);

        // 寻找点源对应的进程
        if (coordx == 1 && coordy == 1 && coordz == 0)
        {
            // 转换坐标后的点源
            tzz[sznew * nxt * nyt + synew * nxt + sxnew] = tzz[sznew * nxt * nyt + synew * nxt + sxnew] - (1 - 2 * PI * PI * F0 * F0 * (tt - T0) * (tt - T0)) * exp(-PI * PI * F0 * F0 * (tt - T0) * (tt - T0)); // 对正应力加爆炸源
            tyy[sznew * nxt * nyt + synew * nxt + sxnew] = tyy[sznew * nxt * nyt + synew * nxt + sxnew] - (1 - 2 * PI * PI * F0 * F0 * (tt - T0) * (tt - T0)) * exp(-PI * PI * F0 * F0 * (tt - T0) * (tt - T0));
            txx[sznew * nxt * nyt + synew * nxt + sxnew] = txx[sznew * nxt * nyt + synew * nxt + sxnew] - (1 - 2 * PI * PI * F0 * F0 * (tt - T0) * (tt - T0)) * exp(-PI * PI * F0 * F0 * (tt - T0) * (tt - T0));
        }
        //  计算质点速度v
        // lwpf_init(NULL);

        athread_spawn(funVelocity, 0);
        athread_join();

        // 打包不连续的数据
        int xx, yy, zz;
        for (zz = 0; zz < nzt; zz++)
        {
            // yoz
            for (yy = 0; yy < nyt; yy++)
            {
                vxSave2X[zz * nyt + yy] = vx[zz * nxt * nyt + yy * nxt + nxt - 2];   // 右侧
                vwxSave2X[zz * nyt + yy] = vwx[zz * nxt * nyt + yy * nxt + nxt - 2]; // 右侧

                vySaveX[zz * nyt + yy] = vy[zz * nxt * nyt + yy * nxt + tran]; // 左侧
                vzSaveX[zz * nyt + yy] = vz[zz * nxt * nyt + yy * nxt + tran]; // 左侧
            }
            // xoz
            for (xx = 0; xx < nxt; xx++)
            {
                vxSaveY[zz * nxt + xx] = vx[zz * nxt * nyt + tran * nxt + xx]; // 后侧
                vzSaveY[zz * nxt + xx] = vz[zz * nxt * nyt + tran * nxt + xx]; // 后侧

                vySave2Y[zz * nxt + xx] = vy[zz * nxt * nyt + (nyt - 2) * nxt + xx];   // 前
                vwySave2Y[zz * nxt + xx] = vwy[zz * nxt * nyt + (nyt - 2) * nxt + xx]; // 前
            }
        }
        // xoy
        for (yy = 0; yy < nyt; yy++)
        {
            for (xx = 0; xx < nxt; xx++)
            {
                vzSave2Z[yy * nxt + xx] = vz[(nzt - 2) * nxt * nyt + yy * nxt + xx];
                vwzSave2Z[yy * nxt + xx] = vwz[(nzt - 2) * nxt * nyt + yy * nxt + xx];

                vxSaveZ[yy * nxt + xx] = vx[tran * nxt * nyt + yy * nxt + xx];
                vySaveZ[yy * nxt + xx] = vy[tran * nxt * nyt + yy * nxt + xx];
            }
        }
        // 将消息进行传递 过渡层的传递
        // 往前传递并接收
        if (forward >= 0)
        {
            MPI_Send(vySave2Y, (nxt * nzt), MPI_FLOAT, forward, 9, MCW);
            MPI_Send(vwySave2Y, (nxt * nzt), MPI_FLOAT, forward, 22, MCW);
            MPI_Recv(vxRecvY, (nxt * nzt), MPI_FLOAT, forward, 6, MCW, &status);
            MPI_Recv(vzRecvY, (nxt * nzt), MPI_FLOAT, forward, 10, MCW, &status);
            for (zz = 0; zz < nzt; zz++)
            {
                for (xx = 0; xx < nxt; xx++)
                {
                    vx[zz * nxt * nyt + (nyt - 1) * nxt + xx] = vxRecvY[zz * nxt + xx];
                    vz[zz * nxt * nyt + (nyt - 1) * nxt + xx] = vzRecvY[zz * nxt + xx];
                }
            }
        }
        if (back >= 0)
        {
            MPI_Recv(vyRecv2Y, (nxt * nzt), MPI_FLOAT, back, 9, MCW, &status);
            MPI_Recv(vwyRecv2Y, (nxt * nzt), MPI_FLOAT, back, 22, MCW, &status);
            MPI_Send(vxSaveY, (nxt * nzt), MPI_FLOAT, back, 6, MCW);
            MPI_Send(vzSaveY, (nxt * nzt), MPI_FLOAT, back, 10, MCW);
            // 解包赋值
            for (zz = 0; zz < nzt; zz++)
            {
                for (xx = 0; xx < nxt; xx++)
                {
                    vy[zz * nxt * nyt + (tran - 1) * nxt + xx] = vyRecv2Y[zz * nxt + xx];
                    vwy[zz * nxt * nyt + (tran - 1) * nxt + xx] = vwyRecv2Y[zz * nxt + xx];
                }
            }
        }
        if (left >= 0)
        {
            MPI_Send(vySaveX, (nyt * nzt), MPI_FLOAT, left, 2, MCW);
            MPI_Send(vzSaveX, (nyt * nzt), MPI_FLOAT, left, 4, MCW);
            MPI_Recv(vxRecv2X, (nyt * nzt), MPI_FLOAT, left, 1, MCW, &status);
            MPI_Recv(vwxRecv2X, (nyt * nzt), MPI_FLOAT, left, 21, MCW, &status);

            for (zz = 0; zz < nzt; zz++)
            {
                for (yy = 0; yy < nyt; yy++)
                {
                    vx[zz * nxt * nyt + yy * nxt + tran - 1] = vxRecv2X[zz * nyt + yy];
                    vwx[zz * nxt * nyt + yy * nxt + tran - 1] = vwxRecv2X[zz * nyt + yy];
                }
            }
        }
        if (right >= 0)
        {
            MPI_Recv(vyRecvX, (nyt * nzt), MPI_FLOAT, right, 2, MCW, &status);
            MPI_Recv(vzRecvX, (nyt * nzt), MPI_FLOAT, right, 4, MCW, &status);
            MPI_Send(vxSave2X, (nyt * nzt), MPI_FLOAT, right, 1, MCW);
            MPI_Send(vwxSave2X, (nyt * nzt), MPI_FLOAT, right, 21, MCW);

            for (zz = 0; zz < nzt; zz++)
            {
                for (yy = 0; yy < nyt; yy++)
                {
                    vy[zz * nxt * nyt + yy * nxt + nxt - 1] = vyRecvX[zz * nyt + yy];
                    vz[zz * nxt * nyt + yy * nxt + nxt - 1] = vzRecvX[zz * nyt + yy];
                }
            }
        }
        if (down >= 0)
        {
            MPI_Send(vxSaveZ, (nxt * nyt), MPI_FLOAT, down, 3, MCW);
            MPI_Send(vySaveZ, (nxt * nyt), MPI_FLOAT, down, 5, MCW);
            MPI_Recv(vzRecv2Z, (nxt * nyt), MPI_FLOAT, down, 7, MCW, &status);
            MPI_Recv(vwzRecv2Z, (nxt * nyt), MPI_FLOAT, down, 23, MCW, &status);
            for (yy = 0; yy < nyt; yy++)
            {
                for (xx = 0; xx < nxt; xx++)
                {
                    vz[(tran - 1) * nxt * nyt + yy * nxt + xx] = vzRecv2Z[yy * nxt + xx];
                    vwz[(tran - 1) * nxt * nyt + yy * nxt + xx] = vwzRecv2Z[yy * nxt + xx];
                }
            }
        }
        if (up >= 0)
        {
            MPI_Recv(vxRecvZ, (nxt * nyt), MPI_FLOAT, up, 3, MCW, &status);
            MPI_Recv(vyRecvZ, (nxt * nyt), MPI_FLOAT, up, 5, MCW, &status);
            MPI_Send(vzSave2Z, (nxt * nyt), MPI_FLOAT, up, 7, MCW);
            MPI_Send(vwzSave2Z, (nxt * nyt), MPI_FLOAT, up, 23, MCW);
            for (yy = 0; yy < nyt; yy++)
            {
                for (xx = 0; xx < nxt; xx++)
                {
                    vx[(nzt - 1) * nxt * nyt + yy * nxt + xx] = vxRecvZ[yy * nxt + xx];
                    vy[(nzt - 1) * nxt * nyt + yy * nxt + xx] = vyRecvZ[yy * nxt + xx];
                }
            }
        }
        MPI_Barrier(MCW);
        //*****************************************************************************************************
        // 计算应力
        //  lwpf_init(NULL);

        athread_spawn(funStress, 0);

        athread_join();

        // lwpf_report_summary(stdout);
        // lwpf_report_detail(stdout);

        // 打包不连续的数据
        for (zz = 0; zz < nzt; zz++)
        {
            // yoz
            for (yy = 0; yy < nyt; yy++)
            {
                txxSaveX[zz * nyt + yy] = txx[zz * nxt * nyt + yy * nxt + tran]; // 左侧
                ssSaveX[zz * nyt + yy] = ss[zz * nxt * nyt + yy * nxt + tran];   // 左侧

                txySave2X[zz * nyt + yy] = txy[zz * nxt * nyt + yy * nxt + nxt - 2]; // 右侧
                txzSave2X[zz * nyt + yy] = txz[zz * nxt * nyt + yy * nxt + nxt - 2]; // 右侧
            }
            // xoz
            for (xx = 0; xx < nxt; xx++)
            {
                tyySaveY[zz * nxt + xx] = tyy[zz * nxt * nyt + tran * nxt + xx];       // 后侧
                ssSaveY[zz * nxt + xx] = ss[zz * nxt * nyt + tran * nxt + xx];         // 后侧
                tyzSave2Y[zz * nxt + xx] = tyz[zz * nxt * nyt + (nyt - 2) * nxt + xx]; // 前
                txySave2Y[zz * nxt + xx] = txy[zz * nxt * nyt + (nyt - 2) * nxt + xx]; // 前
            }
        }
        // xoy
        for (yy = 0; yy < nyt; yy++)
        {
            for (xx = 0; xx < nxt; xx++)
            {
                tzzSaveZ[yy * nxt + xx] = tzz[tran * nxt * nyt + yy * nxt + xx];
                ssSaveZ[yy * nxt + xx] = ss[tran * nxt * nyt + yy * nxt + xx];
                txzSave2Z[yy * nxt + xx] = txz[(nzt - 2) * nxt * nyt + yy * nxt + xx];
                tyzSave2Z[yy * nxt + xx] = tyz[(nzt - 2) * nxt * nyt + yy * nxt + xx];
            }
        }
        // 将消息进行传递 过渡层的传递
        //*****************************************************************************************************
        if (forward >= 0)
        {
            MPI_Send(tyzSave2Y, (nxt * nzt), MPI_FLOAT, forward, 16, MCW);
            MPI_Send(txySave2Y, (nxt * nzt), MPI_FLOAT, forward, 17, MCW);
            MPI_Recv(tyyRecvY, (nxt * nzt), MPI_FLOAT, forward, 15, MCW, &status);
            MPI_Recv(ssRecvY, (nxt * nzt), MPI_FLOAT, forward, 25, MCW, &status);
            for (zz = 0; zz < nzt; zz++)
            {
                for (xx = 0; xx < nxt; xx++)
                {
                    tyy[zz * nxt * nyt + (nyt - 1) * nxt + xx] = tyyRecvY[zz * nxt + xx];
                    ss[zz * nxt * nyt + (nyt - 1) * nxt + xx] = ssRecvY[zz * nxt + xx];
                }
            }
        }
        if (back >= 0)
        {
            MPI_Recv(tyzRecv2Y, (nxt * nzt), MPI_FLOAT, back, 16, MCW, &status);
            MPI_Recv(txyRecv2Y, (nxt * nzt), MPI_FLOAT, back, 17, MCW, &status);
            MPI_Send(tyySaveY, (nxt * nzt), MPI_FLOAT, back, 15, MCW);
            MPI_Send(ssSaveY, (nxt * nzt), MPI_FLOAT, back, 25, MCW);
            for (zz = 0; zz < nzt; zz++)
            {
                for (xx = 0; xx < nxt; xx++)
                {
                    tyz[zz * nxt * nyt + (tran - 1) * nxt + xx] = tyzRecv2Y[zz * nxt + xx];
                    txy[zz * nxt * nyt + (tran - 1) * nxt + xx] = txyRecv2Y[zz * nxt + xx];
                }
            }
        }
        if (left >= 0)
        {
            MPI_Send(txxSaveX, (nyt * nzt), MPI_FLOAT, left, 14, MCW);
            MPI_Send(ssSaveX, (nyt * nzt), MPI_FLOAT, left, 24, MCW);
            MPI_Recv(txyRecv2X, (nyt * nzt), MPI_FLOAT, left, 12, MCW, &status);
            MPI_Recv(txzRecv2X, (nyt * nzt), MPI_FLOAT, left, 13, MCW, &status);
            for (zz = 0; zz < nzt; zz++)
            {
                for (yy = 0; yy < nyt; yy++)
                {
                    txy[zz * nxt * nyt + yy * nxt + tran - 1] = txyRecv2X[zz * nyt + yy];
                    txz[zz * nxt * nyt + yy * nxt + tran - 1] = txzRecv2X[zz * nyt + yy];
                }
            }
        }
        if (right >= 0)
        {
            MPI_Recv(txxRecvX, (nyt * nzt), MPI_FLOAT, right, 14, MCW, &status);
            MPI_Recv(ssRecvX, (nyt * nzt), MPI_FLOAT, right, 24, MCW, &status);
            MPI_Send(txySave2X, (nyt * nzt), MPI_FLOAT, right, 12, MCW);
            MPI_Send(txzSave2X, (nyt * nzt), MPI_FLOAT, right, 13, MCW);
            for (zz = 0; zz < nzt; zz++)
            {
                for (yy = 0; yy < nyt; yy++)
                {
                    txx[zz * nxt * nyt + yy * nxt + nxt - 1] = txxRecvX[zz * nyt + yy];
                    ss[zz * nxt * nyt + yy * nxt + nxt - 1] = ssRecvX[zz * nyt + yy];
                }
            }
        }
        if (down >= 0)
        {
            MPI_Send(tzzSaveZ, (nxt * nyt), MPI_FLOAT, down, 18, MCW);
            MPI_Send(ssSaveZ, (nxt * nyt), MPI_FLOAT, down, 26, MCW);
            MPI_Recv(txzRecv2Z, (nxt * nyt), MPI_FLOAT, down, 19, MCW, &status);
            MPI_Recv(tyzRecv2Z, (nxt * nyt), MPI_FLOAT, down, 20, MCW, &status);
            for (yy = 0; yy < nyt; yy++)
            {
                for (xx = 0; xx < nxt; xx++)
                {
                    txz[(tran - 1) * nxt * nyt + yy * nxt + xx] = txzRecv2Z[yy * nxt + xx];
                    tyz[(tran - 1) * nxt * nyt + yy * nxt + xx] = tyzRecv2Z[yy * nxt + xx];
                }
            }
        }
        if (up >= 0)
        {
            MPI_Recv(tzzRecvZ, (nxt * nyt), MPI_FLOAT, up, 18, MCW, &status);
            MPI_Recv(ssRecvZ, (nxt * nyt), MPI_FLOAT, up, 26, MCW, &status);
            MPI_Send(txzSave2Z, (nxt * nyt), MPI_FLOAT, up, 19, MCW);
            MPI_Send(tyzSave2Z, (nxt * nyt), MPI_FLOAT, up, 20, MCW);
            for (yy = 0; yy < nyt; yy++)
            {
                for (xx = 0; xx < nxt; xx++)
                {
                    tzz[(nzt - 1) * nxt * nyt + yy * nxt + xx] = tzzRecvZ[yy * nxt + xx];
                    ss[(nzt - 1) * nxt * nyt + yy * nxt + xx] = ssRecvZ[yy * nxt + xx];
                }
            }
        }
        //***********************************************************************************************************************
        // 输出波场快照
        for (iz = 0; iz < nzt; iz++)
        {
            for (iy = 0; iy < nyt; iy++)
            {
                for (ix = 0; ix < nxt; ix++)
                {
                    txx3d[iz][iy][ix] = txx[iz * nxt * nyt + iy * nxt + ix];
                }
            }
        }
        // it=1000
        if (myid == 3 && it == 1000)
        {
            char txx3ourceProname[] = "txxpro3 1000.dat";
            wfile3d(txx3ourceProname, txx3d, nzt, nyt, nxt);
        }
        if (myid == 4 && it == 1000)
        {
            char txx4ourceProname[] = "txxpro4 1000.dat";
            wfile3d(txx4ourceProname, txx3d, nzt, nyt, nxt);
        }
        if (myid == 5 && it == 1000)
        {
            char txx5ourceProname[] = "txxpro5 1000.dat";
            wfile3d(txx5ourceProname, txx3d, nzt, nyt, nxt);
        }
        if (myid == 12 && it == 1000)
        {
            char txx12ourceProname[] = "txxpro12 1000.dat";
            wfile3d(txx12ourceProname, txx3d, nzt, nyt, nxt);
        }
        if (myid == 13 && it == 1000)
        {
            char txx13ourceProname[] = "txxpro13 1000.dat";
            wfile3d(txx13ourceProname, txx3d, nzt, nyt, nxt);
        }
        if (myid == 14 && it == 1000)
        {
            char txx14ourceProname[] = "txxpro14 1000.dat";
            wfile3d(txx14ourceProname, txx3d, nzt, nyt, nxt);
        }
        if (myid == 21 && it == 1000)
        {
            char txx21ourceProname[] = "txxpro21 1000.dat";
            wfile3d(txx21ourceProname, txx3d, nzt, nyt, nxt);
        }
        if (myid == 22 && it == 1000)
        {
            char txx22ourceProname[] = "txxpro22 1000.dat";
            wfile3d(txx22ourceProname, txx3d, nzt, nyt, nxt);
        }
        if (myid == 23 && it == 1000)
        {
            char txx23ourceProname[] = "txxpro23 1000.dat";
            wfile3d(txx23ourceProname, txx3d, nzt, nyt, nxt);
        }
        // it=2000
        if (myid == 3 && it == 2000)
        {
            char txx3ource2Proname[] = "txxpro3 2000.dat";
            wfile3d(txx3ource2Proname, txx3d, nzt, nyt, nxt);
        }
        if (myid == 4 && it == 2000)
        {
            char txx4ource2Proname[] = "txxpro4 2000.dat";
            wfile3d(txx4ource2Proname, txx3d, nzt, nyt, nxt);
        }
        if (myid == 5 && it == 2000)
        {
            char txx5ource2Proname[] = "txxpro5 2000.dat";
            wfile3d(txx5ource2Proname, txx3d, nzt, nyt, nxt);
        }
        if (myid == 12 && it == 2000)
        {
            char txx12ource2Proname[] = "txxpro12 2000.dat";
            wfile3d(txx12ource2Proname, txx3d, nzt, nyt, nxt);
        }
        if (myid == 13 && it == 2000)
        {
            char txx13ource2Proname[] = "txxpro13 2000.dat";
            wfile3d(txx13ource2Proname, txx3d, nzt, nyt, nxt);
        }
        if (myid == 14 && it == 2000)
        {
            char txx14ource2Proname[] = "txxpro14 2000.dat";
            wfile3d(txx14ource2Proname, txx3d, nzt, nyt, nxt);
        }
        if (myid == 21 && it == 2000)
        {
            char txx21ource2Proname[] = "txxpro21 2000.dat";
            wfile3d(txx21ource2Proname, txx3d, nzt, nyt, nxt);
        }
        if (myid == 22 && it == 2000)
        {
            char txx22ource2Proname[] = "txxpro22 2000.dat";
            wfile3d(txx22ource2Proname, txx3d, nzt, nyt, nxt);
        }
        if (myid == 23 && it == 2000)
        {
            char txx23ource2Proname[] = "txxpro23 2000.dat";
            wfile3d(txx23ource2Proname, txx3d, nzt, nyt, nxt);
        }
        // it=3000
        if (myid == 3 && it == 3000)
        {
            char txx3ource3Proname[] = "txxpro3 3000.dat";
            wfile3d(txx3ource3Proname, txx3d, nzt, nyt, nxt);
        }
        if (myid == 4 && it == 3000)
        {
            char txx4ource3Proname[] = "txxpro4 3000.dat";
            wfile3d(txx4ource3Proname, txx3d, nzt, nyt, nxt);
        }
        if (myid == 5 && it == 3000)
        {
            char txx5ource3Proname[] = "txxpro5 3000.dat";
            wfile3d(txx5ource3Proname, txx3d, nzt, nyt, nxt);
        }
        if (myid == 12 && it == 3000)
        {
            char txx12ource3Proname[] = "txxpro12 3000.dat";
            wfile3d(txx12ource3Proname, txx3d, nzt, nyt, nxt);
        }
        if (myid == 13 && it == 3000)
        {
            char txx13ource3Proname[] = "txxpro13 3000.dat";
            wfile3d(txx13ource3Proname, txx3d, nzt, nyt, nxt);
        }
        if (myid == 14 && it == 3000)
        {
            char txx14ource3Proname[] = "txxpro14 3000.dat";
            wfile3d(txx14ource3Proname, txx3d, nzt, nyt, nxt);
        }
        if (myid == 21 && it == 3000)
        {
            char txx21ource3Proname[] = "txxpro21 3000.dat";
            wfile3d(txx21ource3Proname, txx3d, nzt, nyt, nxt);
        }
        if (myid == 22 && it == 3000)
        {
            char txx22ource3Proname[] = "txxpro22 3000.dat";
            wfile3d(txx22ource3Proname, txx3d, nzt, nyt, nxt);
        }
        if (myid == 23 && it == 3000)
        {
            char txx23ource3Proname[] = "txxpro23 3000.dat";
            wfile3d(txx23ource3Proname, txx3d, nzt, nyt, nxt);
        }

        // 记录地震点源处
        if (coordx == 1 && coordy == 1 && coordz == 0)
        {
            if (it % 1 == 0)
            {
                for (int sisz = 0; sisz < nnn; sisz++)
                {

                    sis_x[sisz][it] = txx3d[sisz][synew][sxnew];
                }
            }
        }
        if (coordx == 1 && coordy == 1 && coordz == 1)
        {
            if (it % 1 == 0)
            {
                for (int sisz = 0; sisz < nnn; sisz++)
                {
                    sis_x2[sisz][it] = txx3d[sisz][synew][sxnew];
                }
            }
        }
        if (coordx == 1 && coordy == 1 && coordz == 2)
        {
            if (it % 1 == 0)
            {
                for (int sisz = 0; sisz < nnn; sisz++)
                {
                    sis_x3[sisz][it] = txx3d[sisz][synew][sxnew];
                }
            }
        }
    }
    // 结束从核
    athread_halt();
    finish = clock();
    printf("myid  = %d   %f seconds\n", myid, (double)(finish - start) / CLOCKS_PER_SEC);
    // 输出波场快照
    if (coordx == 1 && coordy == 1 && coordz == 0)
    {
        char sisxname[] = "sisx.dat";
        wfile(sisxname, sis_x, nnn, NT);
    }
    if (coordx == 1 && coordy == 1 && coordz == 1)
    {
        char sisx2name[] = "sisx2.dat";
        wfile(sisx2name, sis_x2, nnn, NT);
    }
    if (coordx == 1 && coordy == 1 && coordz == 2)
    {
        char sisx3name[] = "sisx3.dat";
        wfile(sisx3name, sis_x3, nnn, NT);
    }
    // 释放动态空间
    free_space3d(txx3d, nzt, nyt);
    // 测试参数
    free(rho_ext);
    free(vs);
    free(vp);
    free(vf);
    free(rhof);
    free(rhos);
    free(mu_ext);
    free(M);
    free(C);
    free(HH);
    free(H2u);
    free(C1);
    free(C2);
    free(tzz);
    free(tyy);
    free(txx);
    free(txy);
    free(txz);
    free(tyz);
    free(ss);
    free(vx);
    free(vy);
    free(vz);
    free(vwx);
    free(vwy);
    free(vwz);
    free(vwx2);
    free(vwy2);
    free(vwz2);
    free(dxi);
    free(dxi2);
    free(dyj);
    free(dyj2);
    free(dzk);
    free(dzk2);
    free(edxi);
    free(edxi2);
    free(edyj);
    free(edyj2);
    free(edzk);
    free(edzk2);
    free(muxz);
    free(muxy);
    free(muyz);
    free(DxVxPre);
    free(DyVyPre);
    free(DzVzPre);
    free(DyVxPre);
    free(DxVyPre);
    free(DzVxPre);
    free(DxVzPre);
    free(DzVyPre);
    free(DyVzPre);
    free(DxvwxPre);
    free(DyvwyPre);
    free(DzvwzPre);
    free(pmlxVx);
    free(pmlyVy);
    free(pmlzVz);
    free(pmlzVx);
    free(pmlxVz);
    free(pmlyVx);
    free(pmlxVy);
    free(pmlzVy);
    free(pmlyVz);
    free(pmlxVwx);
    free(pmlyVwy);
    free(pmlzVwz);
    free(pmlxSxx);
    free(pmlySxy);
    free(pmlzSxz);
    free(pmlxSxy);
    free(pmlySyy);
    free(pmlzSyz);
    free(pmlxSxz);
    free(pmlySyz);
    free(pmlzSzz);
    free(pmlxss);
    free(pmlyss);
    free(pmlzss);
    free(DxSxxPre);
    free(DySxyPre);
    free(DzSxzPre);
    free(DxSxyPre);
    free(DySyyPre);
    free(DzSyzPre);
    free(DxSxzPre);
    free(DySyzPre);
    free(DzSzzPre);
    free(DxssPre);
    free(DyssPre);
    free(DzssPre);
    free_space2d(sis_x, nnn);
    free_space2d(sis_x2, nnn);
    free_space2d(sis_x3, nnn);
    free_space2d(sis_z, nnn);
    free_space2d(sis_y, nnn);
    free_space2d(sis_vx, nnn);
    free(vxSave2X);
    free(vySave2Y);
    free(vzSave2Z);
    free(vwxSave2X);
    free(vwySave2Y);
    free(vwzSave2Z);
    free(vxRecv2X);
    free(vwxRecv2X);
    free(vyRecv2Y);
    free(vwyRecv2Y);
    free(vzRecv2Z);
    free(vwzRecv2Z);
    free(vySaveX);
    free(vzSaveX);
    free(vxSaveY);
    free(vzSaveY);
    free(vxSaveZ);
    free(vySaveZ);
    free(vyRecvX);
    free(vzRecvX);
    free(vxRecvY);
    free(vzRecvY);
    free(vxRecvZ);
    free(vyRecvZ);
    free(txxSaveX);
    free(ssSaveX);
    free(txySave2X);
    free(txzSave2X);
    free(tyySaveY);
    free(ssSaveY);
    free(tyzSave2Y);
    free(txySave2Y);
    free(txxRecvX);
    free(ssRecvX);
    free(txyRecv2X);
    free(txzRecv2X);
    free(tyyRecvY);
    free(ssRecvY);
    free(tyzRecv2Y);
    free(txyRecv2Y);
    free(tzzSaveZ);
    free(ssSaveZ);
    free(txzRecv2Z);
    free(tyzRecv2Z);
    free(tzzRecvZ);
    free(ssRecvZ);
    free(txzSave2Z);
    free(tyzSave2Z);
    printf("\\Press any key to exit program...");
    MPI_Finalize();
    return 0;
}
// 申请二维动态数组
float **space2d(int nr, int nc)
{
    float **a;
    int i;
    a = (float **)calloc(nr, sizeof(float *));
    for (i = 0; i < nr; i++)
    {
        a[i] = (float *)calloc(nc, sizeof(float));
    }

    return a;
}
// 申请三维动态数组
float ***space3d(int nr, int ny, int nc)
{
    float ***a;
    int i, j, k;
    a = (float ***)malloc(sizeof(float **) * nr);
    for (i = 0; i < nr; i++)
    {
        a[i] = (float **)malloc(sizeof(float *) * ny);
    }
    for (i = 0; i < nr; i++)
    {
        for (j = 0; j < ny; j++)
        {
            a[i][j] = (float *)malloc(sizeof(float) * nc); // sizeof(float) nc改为sizeof(float)*nc
        }
    }
    for (i = 0; i < nr; i++)
        for (j = 0; j < ny; j++)
            for (k = 0; k < nc; k++)
            {
                a[i][j][k] = 0.0f;
            }

    return a;
}
// 释放二维动态数组
void free_space2d(float **a, int nr)
{
    int i;
    for (i = 0; i < nr; i++)
        free(a[i]);
    free(a);
}
void free_space3d(float ***a, int nr, int ny)
{
    int i, j;
    for (i = 0; i < nr; i++)
    {
        for (j = 0; j < ny; j++)
        {
            free(a[i][j]);
        }
    }
    for (i = 0; i < nr; i++)
    {
        free(a[i]);
    }
    free(a);
}
void wfile1d(char filename[], float *data, int nr)
{
    int i, j;
    FILE *fp;
    fp = fopen(filename, "wt");

    for (i = 0; i < nr; i++)
    {

        fprintf(fp, "%e ", data[i]);

        fprintf(fp, "\n");
    }
    //          fwrite(&data[i][j],1,sizeof(float),fp);
    fclose(fp);
}
// 将二进制数据写入文件—二维
void wfile(char filename[], float **data, int nr, int nc)
{
    int i, j;
    FILE *fp;
    fp = fopen(filename, "wt");

    for (i = 0; i < nr; i++)
    {
        for (j = 0; j < nc; j++)
        {
            fprintf(fp, "%e ", data[i][j]);
            if ((j + 1) % nc == 0)
                fprintf(fp, "\n");
        }
        fprintf(fp, "\n");
    }
    //          fwrite(&data[i][j],1,sizeof(float),fp);
    fclose(fp);
}
// 将二进制数据写入文件—三维
void wfile3d(char filename[], float ***data, int nr, int ny, int nc)
{
    int i, j, k;
    FILE *fp;
    fp = fopen(filename, "wt");
    /*
        for (int i = 0; i<nr; i++)
        {
            fwrite(data[i], sizeof(float), nc, fp);
        }
    */
    {
        for (i = 0; i < nr; i++)
        {
            for (k = 0; k < nc; k++)
            {
                j = 25;
                fprintf(fp, "%e ", data[i][j][k]);
                if ((k + 1) % nc == 0)
                    fprintf(fp, "\n");
            }
            fprintf(fp, "\n");
        }
    }
    //          fwrite(&data[i][j],1,sizeof(float),fp);
    fclose(fp);
}
// 将二进制数据写入文件—三维x0y direction
void wfile3dy(char filename[], float ***data, int nr, int ny, int nc)
{
    int i, j, k;
    FILE *fp;
    fp = fopen(filename, "wt");
    {
        for (i = 0; i < nr; i++)
        {
            for (k = 0; k < nc; k++)
            {
                j = 48;
                fprintf(fp, "%e ", data[j][i][k]);
                if ((k + 1) % nc == 0)
                    fprintf(fp, "\n");
            }
            fprintf(fp, "\n");
        }
    }
    fclose(fp);
}
// 建立地质模型
void create_model(float *vp, float *vs, float *rho, float *vf, float *rhof, float *mu, int nr, int ny, int nc, int myid, int coord[], float *rhos, float *M, float *C, float *C1, float *C2, float *HH, float *H2u)
{
    int ix, iy, iz;
    // 井孔半径
    int R = 10;
    int p0[PZ], p1[PZ], p2[PZ], p3[PZ], p4[PZ];
    float Ks1, Kd1, Kf1, a1, D1, tao, eta, m, perm, por;
    int process0, process;
    float vps, vss, rhoss; // 固体颗粒的速度
    float acr = sqrt(3);
    vps = 6500;
    vss = 4000, rhoss = 3200;
    m = 8;                     // 无量纲常数
    eta = 1.0 * pow(10.0, -3); // 流体粘滞系数
    // xyz各个方向上总的网格数
    int Xnumberall = PX * nc;
    int Ynumberall = PY * ny;
    int Znumberall = PZ * nr;
    // printf("xnumberall = %d", Xnumberall);
    // 获得井轴的mpi坐标
    int boreholeX = floor((Xnumberall / 2) / nc);
    int boreholeY = floor((Ynumberall / 2) / ny);
    int coordx = coord[0];
    int coordy = coord[1];
    printf("coordx = % d\t coordy = %d\t coordxx = %d\t coordyy = %d\n", coordx, coordy, boreholeX, boreholeY);

    // 当井孔在一个进程中，没有超出边界时
    // if (R <= nc)
    //{
    if (boreholeX == coordx && boreholeY == coordy)
    {
        for (iz = 0; iz < nr; iz++)
            for (iy = 0; iy < ny; iy++)
                for (ix = 0; ix < nc; ix++)
                    if (((ix - ((Xnumberall / 2 - nc))) * (ix - ((Xnumberall / 2 - nc))) + (iy - ((Ynumberall / 2 - nc))) * (iy - ((Ynumberall / 2 - nc)))) <= R * R)
                    {
                        // 竖直井孔%%%%%%
                        vp[iz * nc * ny + iy * nc + ix] = 1500.0f;
                        vs[iz * nc * ny + iy * nc + ix] = 0.0f;
                        vf[iz * nc * ny + iy * nc + ix] = 1500.0f;
                        rho[iz * nc * ny + iy * nc + ix] = 1000.0f;
                        rhof[iz * nc * ny + iy * nc + ix] = 1000.0f;
                        rhos[iz * nc * ny + iy * nc + ix] = 1000.0f;
                        por = 1.0;
                        mu[iz * nc * ny + iy * nc + ix] = rho[iz * nc * ny + iy * nc + ix] * vs[iz * nc * ny + iy * nc + ix] * vs[iz * nc * ny + iy * nc + ix];
                        Kd1 = 0.0;                                                                                                   // 骨架压缩模量，声波测井原理与应用，P39
                        Ks1 = rhof[iz * nc * ny + iy * nc + ix] * vp[iz * nc * ny + iy * nc + ix] * vp[iz * nc * ny + iy * nc + ix]; // 岩石固态颗粒的体积模量
                        Kf1 = rhof[iz * nc * ny + iy * nc + ix] * vf[iz * nc * ny + iy * nc + ix] * vf[iz * nc * ny + iy * nc + ix]; // 孔隙流体的体积压缩模量
                        C[iz * nc * ny + iy * nc + ix] = Kf1;
                        M[iz * nc * ny + iy * nc + ix] = Kf1;
                        HH[iz * nc * ny + iy * nc + ix] = Kf1;
                        H2u[iz * nc * ny + iy * nc + ix] = Kf1;
                        C1[iz * nc * ny + iy * nc + ix] = 0.0f;
                        C2[iz * nc * ny + iy * nc + ix] = rhof[iz * nc * ny + iy * nc + ix];
                    }
                    else
                    {
                        vp[iz * nc * ny + iy * nc + ix] = 4000.0f;   // 地层骨架纵波
                        vs[iz * nc * ny + iy * nc + ix] = 2700.0f;   // 地层骨架横波
                        rhos[iz * nc * ny + iy * nc + ix] = 2650.0f; // 固体颗粒密度
                        rhof[iz * nc * ny + iy * nc + ix] = 1000.0f; // 孔隙流体密度
                        vf[iz * nc * ny + iy * nc + ix] = 1500.0f;   // 孔隙流体速度
                        // por = 0.0001;                                // 孔隙度(弹性地层情况)
                        por = 0.1;
                        rho[iz * nc * ny + iy * nc + ix] = (1 - por) * rhos[iz * nc * ny + iy * nc + ix] + por * rhof[iz * nc * ny + iy * nc + ix]; // 地层的密度
                        // perm = 0.0001 * pow(10.0, -12);// 达西渗透率
                        perm = 2 * pow(10.0, -12);
                        mu[iz * nc * ny + iy * nc + ix] = (1 - por) * rhos[iz * nc * ny + iy * nc + ix] * vs[iz * nc * ny + iy * nc + ix] * vs[iz * nc * ny + iy * nc + ix];                                                       // 孔隙地层的剪切模量
                        Kd1 = rhos[iz * nc * ny + iy * nc + ix] * (1 - por) * (vp[iz * nc * ny + iy * nc + ix] * vp[iz * nc * ny + iy * nc + ix] - vs[iz * nc * ny + iy * nc + ix] * vs[iz * nc * ny + iy * nc + ix] * 4.0 / 3.0); // 干岩石（框架）体积弹性模量（声波测井原理与应用，P39）
                        Ks1 = rhos[iz * nc * ny + iy * nc + ix] * (vp[iz * nc * ny + iy * nc + ix] * vp[iz * nc * ny + iy * nc + ix] - vs[iz * nc * ny + iy * nc + ix] * vs[iz * nc * ny + iy * nc + ix] * 4.0 / 3.0);             // 岩石固态颗粒的体积模量
                        Kf1 = rhof[iz * nc * ny + iy * nc + ix] * vf[iz * nc * ny + iy * nc + ix] * vf[iz * nc * ny + iy * nc + ix];                                                                                               // 孔隙流体的体积弹性模量

                        tao = 3.0;          // 孔隙弯曲系数（弯曲度）
                        a1 = 1 - Kd1 / Ks1; // Biot-Wills常数
                        M[iz * nc * ny + iy * nc + ix] = Kf1 * Ks1 / (por * Ks1 + (a1 - por) * Kf1);
                        HH[iz * nc * ny + iy * nc + ix] = a1 * a1 * M[iz * nc * ny + iy * nc + ix] + Kd1 + mu[iz * nc * ny + iy * nc + ix] * 4.0 / 3.0; // Gassmann方程
                        H2u[iz * nc * ny + iy * nc + ix] = HH[iz * nc * ny + iy * nc + ix] - 2 * mu[iz * nc * ny + iy * nc + ix];                       //(H-2G)项
                        C[iz * nc * ny + iy * nc + ix] = M[iz * nc * ny + iy * nc + ix] * a1;

                        C1[iz * nc * ny + iy * nc + ix] = eta / perm;
                        C2[iz * nc * ny + iy * nc + ix] = (1 + 2 / m) * tao * rhof[iz * nc * ny + iy * nc + ix] / por;
                    }
    }
    else
    {
        for (iz = 0; iz < nr; iz++)
            for (iy = 0; iy < ny; iy++)
                for (ix = 0; ix < nc; ix++)
                {
                    vp[iz * nc * ny + iy * nc + ix] = 4000.0f;   // 纵波
                    vs[iz * nc * ny + iy * nc + ix] = 2700.0f;   // 横波
                    rhos[iz * nc * ny + iy * nc + ix] = 2650.0f; // 密度
                    rhof[iz * nc * ny + iy * nc + ix] = 1000.0f; // 密度
                    vf[iz * nc * ny + iy * nc + ix] = 1500.0f;
                    // por = 0.0001;
                    por = 0.1;
                    rho[iz * nc * ny + iy * nc + ix] = (1 - por) * rhos[iz * nc * ny + iy * nc + ix] + por * rhof[iz * nc * ny + iy * nc + ix]; // 地层的密度
                    // perm = 0.0001 * pow(10.0, -12);
                    perm = 2 * pow(10.0, -12);
                    mu[iz * nc * ny + iy * nc + ix] = (1 - por) * rhos[iz * nc * ny + iy * nc + ix] * vs[iz * nc * ny + iy * nc + ix] * vs[iz * nc * ny + iy * nc + ix];
                    // 干岩石体积弹性模量，声波测井原理与应用，P39
                    Kd1 = rhos[iz * nc * ny + iy * nc + ix] * (1 - por) * (vp[iz * nc * ny + iy * nc + ix] * vp[iz * nc * ny + iy * nc + ix] - vs[iz * nc * ny + iy * nc + ix] * vs[iz * nc * ny + iy * nc + ix] * 4.0 / 3.0);
                    // 岩石固态颗粒的体积模量
                    Ks1 = rhos[iz * nc * ny + iy * nc + ix] * (vp[iz * nc * ny + iy * nc + ix] * vp[iz * nc * ny + iy * nc + ix] - vs[iz * nc * ny + iy * nc + ix] * vs[iz * nc * ny + iy * nc + ix] * 4.0 / 3.0);
                    // 孔隙流体的体积压缩模量
                    Kf1 = rhof[iz * nc * ny + iy * nc + ix] * vf[iz * nc * ny + iy * nc + ix] * vf[iz * nc * ny + iy * nc + ix];
                    tao = 3.0;
                    a1 = 1 - Kd1 / Ks1;
                    M[iz * nc * ny + iy * nc + ix] = Kf1 * Ks1 / (por * Ks1 + (a1 - por) * Kf1);
                    HH[iz * nc * ny + iy * nc + ix] = a1 * a1 * M[iz * nc * ny + iy * nc + ix] + Kd1 + mu[iz * nc * ny + iy * nc + ix] * 4.0 / 3.0;
                    H2u[iz * nc * ny + iy * nc + ix] = HH[iz * nc * ny + iy * nc + ix] - 2 * mu[iz * nc * ny + iy * nc + ix];
                    C[iz * nc * ny + iy * nc + ix] = M[iz * nc * ny + iy * nc + ix] * a1;

                    C1[iz * nc * ny + iy * nc + ix] = eta / perm;
                    C2[iz * nc * ny + iy * nc + ix] = (1 + 2 / m) * tao * rhof[iz * nc * ny + iy * nc + ix] / por;
                }
    }
}
