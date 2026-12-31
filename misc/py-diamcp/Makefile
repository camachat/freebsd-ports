PORTNAME=	diamcp
DISTVERSION=	2.0.0
PORTREVISION=	1
CATEGORIES=	misc python
PKGNAMEPREFIX=	${PYTHON_PKGNAMEPREFIX}

MAINTAINER=	eric@camachat.org
COMMENT=	Local MCP server for web search, web page reading and market quotes
WWW=		https://github.com/camachat/diaMCP

LICENSE=	MIT
LICENSE_FILE=	${WRKSRC}/LICENSE

RUN_DEPENDS=	${PYTHON_PKGNAMEPREFIX}cachetools>=8.0.5:devel/py-cachetools@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}curl-cffi>=0.17.1:ftp/py-curl-cffi@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}ddgs>=9.16.1:www/py-ddgs@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}h2>=0:www/py-h2@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}httpx>=0.29.0:www/py-httpx@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}mcp>=2.3.0:misc/py-mcp@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}pydantic2>=2.14.4:devel/py-pydantic2@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}pypdf>=6.21.4:print/py-pypdf@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}selectolax>=0.4.8:www/py-selectolax@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}starlette>=0:www/py-starlette@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}trafilatura>=2.4.0:www/py-trafilatura@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}uvicorn>=0.58.0:www/py-uvicorn@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}yfinance>=1.9.0:finance/py-yfinance@${PY_FLAVOR} \
		curl-impersonate>=2.4.2:ftp/curl-impersonate
TEST_DEPENDS=	${PYTHON_PKGNAMEPREFIX}pytest>=0:devel/py-pytest@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}respx>=0:www/py-respx@${PY_FLAVOR}

USES=		python:3.12+
USE_GITHUB=	yes
GH_ACCOUNT=	camachat
GH_PROJECT=	diaMCP
GH_TAGNAME=	506ceb6
USE_RC_SUBR=	diamcp

NO_ARCH=	yes
NO_BUILD=	yes

SUB_FILES=	diamcp.sh pkg-message
SUB_LIST=	PYTHON_CMD=${PYTHON_CMD}

PORTDOCS=	AGENTS.md CHANGELOG.md

OPTIONS_DEFINE=	DOCS RENDERJS
RENDERJS_DESC=	Render JavaScript pages in headless Chromium (Playwright)

RENDERJS_RUN_DEPENDS=	${PYTHON_PKGNAMEPREFIX}playwright>=1.58.0:www/py-playwright@${PY_FLAVOR}

do-install:
	@${MKDIR} ${STAGEDIR}${DATADIR}/tools
	${INSTALL_DATA} ${WRKSRC}/server.py ${STAGEDIR}${DATADIR}
	${INSTALL_DATA} ${WRKSRC}/tools/*.py ${STAGEDIR}${DATADIR}/tools
	${INSTALL_SCRIPT} ${WRKDIR}/diamcp.sh ${STAGEDIR}${PREFIX}/bin/diamcp
	${INSTALL_DATA} ${WRKSRC}/.env.example ${STAGEDIR}${PREFIX}/etc/diamcp.env.sample

do-install-DOCS-on:
	@${MKDIR} ${STAGEDIR}${DOCSDIR}
	${INSTALL_DATA} ${PORTDOCS:S|^|${WRKSRC}/|} ${STAGEDIR}${DOCSDIR}

do-test:
	@cd ${WRKSRC} && ${SETENV} ${TEST_ENV} ${PYTHON_CMD} -m pytest -q -p no:cacheprovider

.include <bsd.port.mk>
