/* gcc -Wall -O2 -I../nvrtc_DLL_wrapper -o appli.exe appli.c
 *
 */
#include <windows.h>
#include <winbase.h>

#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <math.h>

#include "nvrtc_wrap.h"

const char * vectorAdd_kernel_src =
"extern \"C\" __global__ void vectorAdd(const float *A, const float *B, float *C, int numElements)\n"
"{\n"
"int i = blockDim.x * blockIdx.x + threadIdx.x;\n"
"if	( i < numElements ) {\n"
	"C[i] = A[i] + B[i];\n"
	"}\n"
"}\n"
"extern \"C\" __global__ void vectorSub(const float *A, const float *B, float *C, int numElements)\n"
"{\n"
"int i = blockDim.x * blockIdx.x + threadIdx.x;\n"
"if	( i < numElements ) {\n"
	"C[i] = A[i] - B[i];\n"
	"}\n"
"}\n";

// DLL import error handling
const char * DLL_last_error = "";

// pointers to the imported functions
CW_init_type  CW_init;
CW_get_device_name_type  CW_get_device_name;
CW_compile_PTX_type  CW_compile_PTX;
CW_compile_load_type  CW_compile_load;
CW_get_func_addr_type CW_get_func_addr;
CW_malloc_type  CW_malloc;
CW_free_type  CW_free;
CW_memcpy_HtoD_type  CW_memcpy_HtoD;
CW_memcpy_DtoH_type  CW_memcpy_DtoH;
CW_launch_type CW_launch;
CW_wait_sync_type CW_wait_sync;

// import all functions
int CW_DLL_import( const char * dll_name )
{
struct stat dll_stat;
if 	( stat( dll_name, &dll_stat ) )
	{
	DLL_last_error = "DLL file not found\n";
	return 1;
	}
// DLL handle
HINSTANCE libHandle;
libHandle = LoadLibrary( dll_name );
if	( libHandle == NULL )
	{
	DLL_last_error = "DLL loading failed\n"
	"please check that CUDA DLLs are in the path";
	return 1;
	}

CW_init = (CW_init_type) GetProcAddress( libHandle, "CW_init" ); 
if	( CW_init == NULL )
	{
	DLL_last_error = "getting CW_init address failed";
	return 1;
        }

CW_get_device_name = (CW_get_device_name_type) GetProcAddress( libHandle, "CW_get_device_name" ); 
if	( CW_get_device_name == NULL )
	{
	DLL_last_error = "getting CW_get_device_name address failed";
	return 1;
        }

CW_compile_PTX = (CW_compile_PTX_type) GetProcAddress( libHandle, "CW_compile_PTX" ); 
if	( CW_compile_PTX == NULL )
	{
	DLL_last_error = "getting CW_compile_PTX address failed";
	return 1;
        }

CW_compile_load = (CW_compile_load_type) GetProcAddress( libHandle, "CW_compile_load" ); 
if	( CW_compile_load == NULL )
	{
	DLL_last_error = "getting CW_compile_load address failed";
	return 1;
        }

CW_get_func_addr = (CW_get_func_addr_type) GetProcAddress( libHandle, "CW_get_func_addr" ); 
if	( CW_get_func_addr == NULL )
	{
	DLL_last_error = "getting CW_get_func_addr address failed";
	return 1;
	}

CW_malloc = (CW_malloc_type) GetProcAddress( libHandle, "CW_malloc" ); 
if	( CW_malloc == NULL )
	{
	DLL_last_error = "getting CW_malloc address failed";
	return 1;
	}

CW_free = (CW_free_type) GetProcAddress( libHandle, "CW_free" ); 
if	( CW_free == NULL )
	{
	DLL_last_error = "getting CW_free address failed";
	return 1;
	}

CW_memcpy_HtoD = (CW_memcpy_HtoD_type) GetProcAddress( libHandle, "CW_memcpy_HtoD" ); 
if	( CW_memcpy_HtoD == NULL )
	{
	DLL_last_error = "getting CW_memcpy_HtoD address failed";
	return 1;
	}

CW_memcpy_DtoH = (CW_memcpy_DtoH_type) GetProcAddress( libHandle, "CW_memcpy_DtoH" ); 
if	( CW_memcpy_DtoH == NULL )
	{
	DLL_last_error = "getting CW_memcpy_DtoH address failed";
	return 1;
	}

CW_launch = (CW_launch_type) GetProcAddress( libHandle, "CW_launch" ); 
if	( CW_launch == NULL )
	{
	DLL_last_error = "getting CW_launch address failed";
	return 1;
	}

CW_wait_sync = (CW_wait_sync_type) GetProcAddress( libHandle, "CW_wait_sync" ); 
if	( CW_wait_sync == NULL )
	{
	DLL_last_error = "getting CW_wait_sync address failed";
	return 1;
	}

/*
CW_ = (CW__type) GetProcAddress( libHandle, "CW_" ); 
if	( CW_ == NULL )
	{
	DLL_last_error = "getting CW_ address failed";
	return 1;
	}
*/

return 0;
}

int main( int argc, char ** argv )
{
// nom de la DLL
const char * dll_name = "vectorAdd_nvrtc_dll.dll";

int vectsize = 512;
if	( argc > 1 )
	vectsize = atoi(argv[1]); 

if	( argc > 2 )
	dll_name = argv[2]; 

if	( CW_DLL_import( dll_name ) )
	{
	fprintf( stderr, "DLL %s: %s\n", dll_name, DLL_last_error );
	exit(1);
	}

// contact the GPU
int device_handle, major, minor;
CW_init( &device_handle, &major, &minor );
printf("GPU connected, capability : %d%d\n", major, minor ); fflush(stdout);

char device_name[128];
CW_get_device_name( device_handle, device_name, sizeof(device_name) );
printf("GPU is %s\n", device_name );

// optionnally watch the assemby src for fun
if	( vectsize == 0 )
	{
	char * PTXtext = NULL;
	CW_compile_PTX( device_handle, vectorAdd_kernel_src, &PTXtext );
	if	( PTXtext )
		printf("PTX code:\n%s", PTXtext );
	return 0;
	}

// else compile the kernel code
size_t cubin_size;
void * module;

CW_compile_load( device_handle, vectorAdd_kernel_src, &module, &cubin_size );
printf("cubin size : %d\n", (int)cubin_size );

// get the function addresses
void * vectorAdd_func, * vectorSub_func;
CW_get_func_addr( &vectorAdd_func, module, "vectorAdd" );
CW_get_func_addr( &vectorSub_func, module, "vectorSub" );

// device is ready,
// prepare the testbench

size_t q_byte = vectsize * sizeof( float );

// Allocate the host input vectors A, B
float *h_A = (float *)malloc(q_byte);
float *h_B = (float *)malloc(q_byte);
// Allocate the host output vector C
float *h_C = (float *)malloc(q_byte);

// Verify that allocations succeeded
if	( h_A == NULL || h_B == NULL || h_C == NULL )
	{
	fprintf(stderr, "Failed to allocate host vectors!\n");
	exit(1);
	}

// Initialize the input data
for	( int i = 0; i < vectsize; ++i )
	{
	h_A[i] = rand() / (float)(RAND_MAX);
	h_B[i] = rand() / (float)(RAND_MAX);
	}

// look at the randomness
printf("A = { %.7f, %.7f, %.7f, %.7f, %.7f, ... }\n", h_A[0], h_A[1], h_A[2], h_A[3], h_A[4] );
printf("B = { %.7f, %.7f, %.7f, %.7f, %.7f, ... }\n", h_B[0], h_B[1], h_B[2], h_B[3], h_B[4] );
fflush(stdout);

// Allocate the device input vectors A, B, C
void * d_A,  * d_B,  * d_C;
CW_malloc( &d_A, q_byte );
CW_malloc( &d_B, q_byte );
CW_malloc( &d_C, q_byte );

// Copy the host input vectors A and B to the device memory
CW_memcpy_HtoD( d_A, h_A, q_byte );
CW_memcpy_HtoD( d_B, h_B, q_byte );

// prepare an array of pointers to the arguments of the kernel function
void * args[4];		// C = A + B
args[0] = (void *)(&d_A);
args[1] = (void *)(&d_B);
args[2] = (void *)(&d_C);
args[3] = (void *)(&vectsize);

// prepare block and grid dimensions
int threadsPerBlock = 256;	// arbitrary, but better a multiple of 32
// division with excess rounding
int blocksPerGrid = ( vectsize + threadsPerBlock - 1 ) / threadsPerBlock;

printf("CUDA kernel launch with %d blocks of %d threads\n", blocksPerGrid, threadsPerBlock );
fflush(stdout);
// Let's go parallel !
CW_launch( vectorAdd_func, blocksPerGrid, 1, 1, threadsPerBlock, 1, 1, 0, NULL, args, NULL );
// we could do somthing while waiting... but not much ;-)
CW_wait_sync();
printf("Done\n");
fflush(stdout);

// Copy the device result vector to the host memory.
CW_memcpy_DtoH( h_C, d_C, q_byte );

printf("C = { %.7f, %.7f, %.7f, %.7f, %.7f, ... }\n", h_C[0], h_C[1], h_C[2], h_C[3], h_C[4] );
fflush(stdout);

// Verify the calculation
for	( int i = 0; i < vectsize; ++i )
	{
	if	( fabs( h_A[i] + h_B[i] - h_C[i] ) > 1e-6 )
		{
		fprintf(stderr, "Result verification failed at element %d!\n", i );
		exit(1);
		}
	}
printf("Test 1 (add) PASSED\n");

// prepare another : C = C - A
args[0] = (void *)(&d_C);
args[1] = (void *)(&d_A);
args[2] = (void *)(&d_C);
args[3] = (void *)(&vectsize);

printf("CUDA kernel launch with %d blocks of %d threads\n", blocksPerGrid, threadsPerBlock );
fflush(stdout);
CW_launch( vectorSub_func, blocksPerGrid, 1, 1, threadsPerBlock, 1, 1, 0, NULL, args, NULL );
CW_wait_sync();
printf("Done\n");
fflush(stdout);

// Copy the device result vector to the host memory.
CW_memcpy_DtoH( h_C, d_C, q_byte );
printf("C = { %.7f, %.7f, %.7f, %.7f, %.7f, ... }\n", h_C[0], h_C[1], h_C[2], h_C[3], h_C[4] );
fflush(stdout);

// prepare another : C = C - B
args[0] = (void *)(&d_C);
args[1] = (void *)(&d_B);
args[2] = (void *)(&d_C);
args[3] = (void *)(&vectsize);

printf("CUDA kernel launch with %d blocks of %d threads\n", blocksPerGrid, threadsPerBlock );
fflush(stdout);
CW_launch( vectorSub_func, blocksPerGrid, 1, 1, threadsPerBlock, 1, 1, 0, NULL, args, NULL );
CW_wait_sync();
printf("Done\n");
fflush(stdout);

// Copy the device result vector to the host memory.
CW_memcpy_DtoH( h_C, d_C, q_byte );
printf("C = { %.7f, %.7f, %.7f, %.7f, %.7f, ... }\n", h_C[0], h_C[1], h_C[2], h_C[3], h_C[4] );
fflush(stdout);

// Free device global memory
CW_free( d_A );
CW_free( d_B );
CW_free( d_C );

// Verify the calculation
for	( int i = 0; i < vectsize; ++i )
	{
	if	( fabs( h_C[i] ) > 1e-6 )
		{
		fprintf(stderr, "Result verification failed at element %d!\n", i );
		exit(1);
		}
	}
printf("Test 2 (sub-sub) PASSED\n");

return 0;
}
