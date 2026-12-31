PORTNAME=	trafilatura
PORTVERSION=	2.4.0
CATEGORIES=	www python textproc
MASTER_SITES=	PYPI
PKGNAMEPREFIX=	${PYTHON_PKGNAMEPREFIX}

MAINTAINER=	eric@camachat.org
COMMENT=	Extract main text and metadata from web pages
WWW=		https://trafilatura.readthedocs.io/en/latest/ \
		https://github.com/adbar/trafilatura

LICENSE=	APACHE20
LICENSE_FILE=	${WRKSRC}/LICENSE

BUILD_DEPENDS=	${PYTHON_PKGNAMEPREFIX}setuptools>=0:devel/py-setuptools@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}wheel>=0:devel/py-wheel@${PY_FLAVOR}
RUN_DEPENDS=	${PYTHON_PKGNAMEPREFIX}certifi>=0:security/py-certifi@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}charset-normalizer>=3.5.3:textproc/py-charset-normalizer@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}courlan>=1.5.0:www/py-courlan@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}htmldate>=1.11.0:www/py-htmldate@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}lxml>=6.1.3:devel/py-lxml@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}urllib3>=2.8.0,1<3,1:net/py-urllib3@${PY_FLAVOR}

USES=		python
USE_PYTHON=	autoplist concurrent pep517

NO_ARCH=	yes

# XXX: drop once devel/py-setuptools >= 77 (PEP 639 license fields)
post-patch:
	@${REINPLACE_CMD} -e 's|^license = \(".*"\)|license = { text = \1 }|' \
		${WRKSRC}/pyproject.toml

.include <bsd.port.mk>
