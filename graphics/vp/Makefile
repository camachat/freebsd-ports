PORTNAME=	vp
DISTVERSION=	1.9
CATEGORIES=	graphics
MASTER_SITES=	https://github.com/erikg/vp/releases/download/v${DISTVERSION}/

MAINTAINER=	erik@elfga.com
COMMENT=	Image viewer and slideshow for X and the console
WWW=		https://github.com/erikg/vp

LICENSE=	GPL-3.0-or-later
LICENSE_FILE=	${WRKSRC}/COPYING

USES=		pkgconfig sdl ssl
USE_SDL=	image2 sdl2

GNU_CONFIGURE=	yes
CONFIGURE_ARGS=	--with-ssl

PLIST_FILES=	bin/vp \
		share/man/man1/vp.1.gz

.include <bsd.port.mk>
