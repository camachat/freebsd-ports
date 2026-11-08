PORTNAME=	taler-merchant
DISTVERSION=	1.6.16
CATEGORIES=	finance
MASTER_SITES=	GNU/taler

MAINTAINER=	adridg@FreeBSD.org
COMMENT=	Privacy-preserving distributed payment system (merchant components)
WWW=		https://www.taler.net/en/

LICENSE=	AGPLv3+ GPLv3+ LGPL21
LICENSE_COMB=	multi
LICENSE_FILE_AGPLv3+ =	${WRKSRC}/COPYING.AGPL
LICENSE_FILE_GPLv3+ =	${WRKSRC}/COPYING.GPL
LICENSE_FILE_LGPL21=	${WRKSRC}/COPYING.LGPL

BUILD_DEPENDS=	makeinfo:print/texinfo
LIB_DEPENDS=	libcurl.so:ftp/curl \
		libdonau.so:finance/donau \
		libgcrypt.so:security/libgcrypt \
		libgnunetpq.so:net/gnunet \
		libgpg-error.so:security/libgpg-error \
		libjansson.so:devel/jansson \
		libltdl.so:devel/libltdl \
		libmicrohttpd.so:www/libmicrohttpd \
		libqrencode.so:graphics/libqrencode \
		libtalerutil.so:finance/taler-exchange

USES=		compiler:c11 cpe gettext-runtime meson pgsql pkgconfig shebangfix
CPE_VENDOR=	gnu
USE_LDCONFIG=	yes

SHEBANG_FILES=	contrib/bump \
		contrib/taler-merchant-dbconfig \
		contrib/uncrustify_precommit \
		debian/taler-merchant.postinst \
		src/backend/taler-merchant-* \
		src/merchant-tools/taler-merchant-*
SHEBANG_GLOB=	*.bash *.py *.sh

LDFLAGS+=	-pthread

INFO=		taler-merchant

.include <bsd.port.mk>
