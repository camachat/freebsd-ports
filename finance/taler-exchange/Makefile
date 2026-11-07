PORTNAME=	taler-exchange
DISTVERSION=	1.6.13
CATEGORIES=	finance
MASTER_SITES=	GNU/taler

MAINTAINER=	adridg@FreeBSD.org
COMMENT=	Privacy-preserving distributed payment system
WWW=		https://www.taler.net/en/

LICENSE=	GPLv3+
LICENSE_FILE=	${WRKSRC}/COPYING

BUILD_DEPENDS=	${PYTHON_PKGNAMEPREFIX}Jinja2>0:devel/py-Jinja2@${PY_FLAVOR} \
		jq>0:textproc/jq \
		makeinfo:print/texinfo
LIB_DEPENDS=	libgnunetpq.so:net/gnunet \
		libmicrohttpd.so:www/libmicrohttpd
# These are lib-dependencies of the benchmark programs
LIB_DEPENDS+=	libcurl.so:ftp/curl \
		libgcrypt.so:security/libgcrypt \
		libgpg-error.so:security/libgpg-error \
		libjansson.so:devel/jansson \
		libsodium.so:security/libsodium \
		libunistring.so:devel/libunistring
RUN_DEPENDS=	jq>0:textproc/jq

USES=		compiler:c11 cpe gettext-runtime meson pgsql pkgconfig python \
		shebangfix sqlite
CPE_VENDOR=	gnu
USE_LDCONFIG=	yes

SHEBANG_FILES=	contrib/bump \
		contrib/taler-* \
		contrib/ci/generate-jobs \
		contrib/ci/run-all-jobs \
		src/kyclogic/taler-exchange-*
SHEBANG_GLOB=	*.bash *.py *.sh

LDFLAGS+=	-pthread

BINARY_ALIAS=	python3=${PYTHON_CMD}

INFO=		taler-auditor taler-developer-manual taler-exchange

.include <bsd.port.mk>
