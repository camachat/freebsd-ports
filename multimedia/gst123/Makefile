PORTNAME=	gst123
DISTVERSION=	1.0.0
CATEGORIES=	multimedia
MASTER_SITES=	https://github.com/swesterfeld/${PORTNAME}/releases/download/${DISTVERSION}/

MAINTAINER=	mce@FreeBSD.org
COMMENT=	Flexible command line player based on gstreamer
WWW=		https://space.twc.de/~stefan/gst123.php

LICENSE=	LGPL-2.0-or-later
LICENSE_FILE=	${WRKSRC}/COPYING

LIB_DEPENDS=	libgraphene-1.0.so:graphics/graphene \
		libvulkan.so:graphics/vulkan-loader

USES=		compiler:c++11-lang gmake gnome gstreamer ncurses pkgconfig \
		tar:bz2
USE_GNOME=	cairo gdkpixbuf gtk40
USE_GSTREAMER=	good libav rust

GNU_CONFIGURE=	yes

PLIST_FILES=	bin/${PORTNAME} share/man/man1/${PORTNAME}.1.gz

do-install:
	${INSTALL_PROGRAM} ${WRKSRC}/src/${PORTNAME} ${STAGEDIR}${PREFIX}/bin
	${INSTALL_MAN} ${WRKSRC}/docs/${PORTNAME}.1 ${STAGEDIR}${PREFIX}/share/man/man1

.include <bsd.port.mk>
