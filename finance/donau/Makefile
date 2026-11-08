PORTNAME=	donau
DISTVERSION=	1.6.6
CATEGORIES=	finance
MASTER_SITES=	GNU/taler

MAINTAINER=	adridg@FreeBSD.org
COMMENT=	Privacy-preserving distributed payment system (donau components)
WWW=		https://www.taler.net/en/

LICENSE=	AGPLv3+
LICENSE_FILE=	${WRKSRC}/COPYING

LIB_DEPENDS=	libcurl.so:ftp/curl \
		libgcrypt.so:security/libgcrypt \
		libgnunetpq.so:net/gnunet \
		libgpg-error.so:security/libgpg-error \
		libjansson.so:devel/jansson \
		libltdl.so:devel/libltdl \
		libmicrohttpd.so:www/libmicrohttpd \
		libqrencode.so:graphics/libqrencode \
		libsodium.so:security/libsodium \
		libtalerutil.so:finance/taler-exchange \
		libunistring.so:devel/libunistring

USES=		compiler:c11 cpe gettext-runtime meson pgsql pkgconfig \
		shebangfix
CPE_VENDOR=	gnu
USE_LDCONFIG=	yes

SHEBANG_FILES=	contrib/bump \
		contrib/donau-dbconfig \
		debian/donau.postinst \
		src/util/donau-config.in
SHEBANG_GLOB=	*.bash *.py *.sh

LDFLAGS+=	-pthread

.include <bsd.port.mk>
