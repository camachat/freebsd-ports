PORTNAME=	redis-pane
DISTVERSIONPREFIX=	v
DISTVERSION=	1.1.2
CATEGORIES=	databases

MAINTAINER=	olgeni@FreeBSD.org
COMMENT=	Terminal user interface for Redis and Valkey
WWW=		https://redis-pane.github.io/redis-pane/ \
		https://github.com/redis-pane/redis-pane

LICENSE=	MIT
LICENSE_FILE=	${WRKSRC}/LICENSE

USES=		cargo
USE_GITHUB=	yes

CARGO_INSTALL_PATH=	crates/app

PLIST_FILES=	bin/redis-pane

.include <bsd.port.mk>
