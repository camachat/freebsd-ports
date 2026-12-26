PORTNAME=	ggml
DISTVERSIONPREFIX=	v
DISTVERSION=	1.3.0
PORTREVISION=	13722
CATEGORIES=	misc # machine-learning
DIST_SUBDIR=	${PORTNAME}-${DISTVERSION}

MAINTAINER=	yuri@FreeBSD.org
COMMENT=	Tensor library for machine learning
WWW=		https://github.com/ggml-org/ggml

LICENSE=	MIT
LICENSE_FILE=	${WRKSRC}/LICENSE

BROKEN_i386=	compilation fails: LLVM ERROR: out of memory

USES=		cmake:testing compiler:c++17-lang llvm:build,min=23 pkgconfig python:run shebangfix
USE_LDCONFIG=	yes

USE_GITHUB=	yes
GH_ACCOUNT=	ggml-org
# GH_ACCOUNT=	ggml-org google:shader KhronosGroup:glslang,spheaders,sptools
# GH_PROJECT=	shaderc:shader glslang:glslang SPIRV-Headers:spheaders \
# 		SPIRV-Tools:sptools
# GH_TAGNAME=	${POP_SHADER}:shader ${POP_GLSLANG}:glslang \
# 		${POP_SPIRV_HEADERS}:spheaders ${POP_SPIRV_TOOLS}:sptools
# 
# # Third-party software sources tagged at specific versions.
# POP_SHADER=		b64fd42c4a2a9d501c47aca5d3571f7673a5e9cc
# POP_GLSLANG=		e1b562a8bed273a02f30b59b66a5d499793cede5
# POP_SPIRV_HEADERS=	04fd3caa1e8267e4d95c806cad901181728e1006
# POP_SPIRV_TOOLS=	ef96ed763b43b59b33b31b362f09a02b729fa1c9

CMAKE_ON=	BUILD_SHARED_LIBS \
		GGML_STANDALONE \
		GGML_CPU \
		GGML_BMI2 \
		GGML_FMA \
		GGML_F16C \
		GGML_SSE42 \
		GGML_AVX \
		GGML_AVX-VNNI \
		GGML_AVX2 \
		GGML_AVX512F \
		GGML_AVX512_VBMI \
		GGML_AVX512_VNNI \
		GGML_AVX512_BF16

CMAKE_OFF=	GGML_NATIVE \
		GGML_BUILD_TESTS \
		GGML_BUILD_EXAMPLES \
		GGML_AMX_TILE \
		GGML_AMX_INT8 \
		GGML_AMX_BF16 \
		GGML_OPENCL_USE_ADRENO_KERNELS \
		GGML_OPENCL_USE_ADRENO_BIN_KERNELS \
		GGML_OPENCL_ADRENO_BIN_KERNELS_FETCH \
		GGML_CUDA

CMAKE_TESTING_ON=	GGML_BUILD_TESTS

SO_SUFFIX=	${DISTVERSION}
SO_MAJOR=	${SO_SUFFIX:C/\..*//}

BINARY_ALIAS=	git=false

PLIST_SUB+=	SO_MAJOR=${SO_MAJOR} SO_SUFFIX=${SO_SUFFIX}

OPTIONS_RADIO=		BLAS
OPTIONS_RADIO_BLAS=	OPENBLAS BLIS
OPTIONS_DEFINE=		OPENCL VULKAN
OPTIONS_DEFAULT=	OPENBLAS VULKAN
OPTIONS_SUB=		yes

VULKAN_CMAKE_BOOL=	GGML_VULKAN
VULKAN_BUILD_DEPENDS=	glslc:graphics/shaderc \
			spirv-headers>0:graphics/spirv-headers \
			vulkan-headers>0:graphics/vulkan-headers
VULKAN_LIB_DEPENDS=	libshaderc_shared.so:graphics/shaderc \
			libvulkan.so:graphics/vulkan-loader

OPENCL_DESC=		Add OpenCL Support
OPENCL_CMAKE_BOOL=	GGML_OPENCL
OPENCL_BUILD_DEPENDS=	opencl>=0:devel/opencl \
			ocl-icd>0:devel/ocl-icd
OPENCL_RUN_DEPENDS=	opencl>=0:devel/opencl \
			ocl-icd>0:devel/ocl-icd

OPENBLAS_LIB_DEPENDS=	libopenblas.so:math/openblas
OPENBLAS_CMAKE_ON=	-DGGML_BLAS=ON -DGGML_BLAS_VENDOR=OpenBLAS

BLIS_DESC=		BLAS-like libraries from BLIS
BLIS_LIB_DEPENDS=	libblis.so:math/blis
BLIS_CMAKE_ON=		-DGGML_BLAS=ON -DGGML_BLAS_VENDOR=FLAME

.include <bsd.port.options.mk>

.if ${PORT_OPTIONS:MOPENBLAS} || ${PORT_OPTIONS:MBLIS}
PLIST_SUB+=		BLAS=""
SUB_LIST+=		BLAS=""
.else
PLIST_SUB+=		BLAS="@comment "
SUB_LIST+=		BLAS="@comment "
.endif

.if ${PORT_OPTIONS:MOPENCL}
PLIST_SUB+=		OPENCL=""
SUB_LIST+=		OPENCL=""
.else
PLIST_SUB+=		OPENCL="@comment "
SUB_LIST+=		OPENCL="@comment "
.endif

# tests as of 0.29.0: 95% tests passed, 1 tests failed out of 21 # 1 test (test-backend-ops) failed due to OOM in a Vulkan device

post-patch:
	@${REINPLACE_CMD} \
		-E 's,^(#pragma OPENCL EXTENSION cl_khr_subgroups),//\1,g' ${WRKSRC}/src/ggml-opencl/kernels/*.cl
	@${REINPLACE_CMD} \
		-e 's,#ifdef INTEL_GPU,#if !defined(ADRENO_GPU),g' ${WRKSRC}/src/ggml-opencl/kernels/*.cl

.include <bsd.port.mk>
