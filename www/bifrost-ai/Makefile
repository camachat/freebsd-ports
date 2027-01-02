PORTNAME=	bifrost
DISTVERSION=	2.10.0
CATEGORIES=	www
MASTER_SITES=	https://github.com/NuLL3rr0r/freebsd-ports-distfiles/releases/download/bifrost-ai-${DISTVERSION}/:npmcache
PKGNAMESUFFIX=	-ai
.if !defined(NPM_CACHE_BOOTSTRAP)
DISTFILES=	${PORTNAME}-npm-cache-${DISTVERSION}.tar.zst:npmcache
.endif

MAINTAINER=	info@babaei.net
COMMENT=	Multi-provider LLM API gateway
WWW=		https://github.com/maximhq/bifrost

LICENSE=	APACHE20
LICENSE_FILE=	${WRKSRC}/../LICENSE

ONLY_FOR_ARCHS=	amd64
ONLY_FOR_ARCHS_REASON=	upstream npm native bindings only support FreeBSD amd64

BUILD_DEPENDS=	npm:www/npm-node24

USES=		go:1.27+,modules nodejs:24,build tar:zstd
USE_GITHUB=	yes
GH_ACCOUNT=	maximhq
GH_TAGNAME=	transports/v${DISTVERSION}
USE_RC_SUBR=	bifrost_ai

GO_MOD_DIST=	https://raw.githubusercontent.com/${GH_ACCOUNT}/${PORTNAME}/${GH_TAGNAME}/transports/
GO_MODULE=	github.com/maximhq/bifrost/transports/v2@v${DISTVERSION}
GO_ENV+=	GOTOOLCHAIN=local \
		GOWORK=off
GO_TARGET=	./bifrost-http:bifrost-http
GO_BUILDFLAGS=	-tags sqlite_static
CGO_ENABLED=	1

MAKE_ENV+=	npm_config_audit=false \
		npm_config_cache=${WRKDIR}/.npm \
		npm_config_fund=false \
		npm_config_offline=true

DOCSDIR=	${PREFIX}/share/doc/${PORTNAME}${PKGNAMESUFFIX}

WRKSRC_SUBDIR=	transports

USERS=		bifrost_ai
GROUPS=		bifrost_ai

PLIST_FILES=	bin/bifrost-http
PORTDOCS=	README.md

OPTIONS_DEFINE=	DOCS

GO_LDFLAGS=	-X main.Version=v${DISTVERSION}

pre-build:
	cd ${WRKSRC}/../ui && ${SETENV} ${MAKE_ENV} npm ci
	cd ${WRKSRC}/../ui && ${SETENV} ${MAKE_ENV} npm run build
	@test -f ${WRKSRC}/bifrost-http/ui/index.html

post-install-DOCS-on:
	@${MKDIR} ${STAGEDIR}${DOCSDIR}
	${INSTALL_DATA} ${WRKSRC}/../README.md ${STAGEDIR}${DOCSDIR}

# (for maintainer) helper target to generate the npm cache tarball.
make-npm-cache: extract build-depends
	@${RM} -r ${WRKDIR}/.npm
	cd ${WRKSRC}/../ui && ${SETENV} ${MAKE_ENV} \
		npm_config_offline=false npm ci
	@${MKDIR} ${DISTDIR}/${DIST_SUBDIR}
	cd ${WRKDIR} && ${TAR} -c --zstd \
		-f ${DISTDIR}/${DIST_SUBDIR}/${PORTNAME}-npm-cache-${DISTVERSION}.tar.zst \
		.npm/_cacache

.include <bsd.port.mk>
