PORTNAME=	advancecomp
DISTVERSION=	3.0
CATEGORIES=	archivers
MASTER_SITES=	https://github.com/amadvance/advancecomp/releases/download/v${DISTVERSION}/

MAINTAINER=	fuz@FreeBSD.org
COMMENT=	Recompression utilities for .ZIP, .PNG, .MNG, and .GZ files
WWW=		http://www.advancemame.it/comp-readme.html

LICENSE=	GPLv3

LIB_DEPENDS=	libzopfli.so:archivers/zopfli

USES=		cpe
CPE_VENDOR=	advancemame

GNU_CONFIGURE=	yes
GNU_CONFIGURE_MANPREFIX=${PREFIX}/share
TEST_TARGET=	check
MAKE_ARGS=	zopfli_SOURCES="" am__objects_2=""
CPPFLAGS+=	-I${LOCALBASE}/include/zopfli
LDFLAGS+=	-L${LOCALBASE}/lib
LIBS+=		-lzopfli

OPTIONS_DEFINE=	BZIP2
OPTIONS_DEFAULT=	BZIP2
BZIP2_CONFIGURE_ON=	--enable-bzip2

.include <bsd.port.mk>
