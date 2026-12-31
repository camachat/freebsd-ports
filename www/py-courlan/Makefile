PORTNAME=	courlan
PORTVERSION=	1.5.0
CATEGORIES=	www python
MASTER_SITES=	PYPI
PKGNAMEPREFIX=	${PYTHON_PKGNAMEPREFIX}

MAINTAINER=	eric@camachat.org
COMMENT=	Clean, filter and sample URLs for web crawling
WWW=		https://courlan.readthedocs.io/en/latest/ \
		https://github.com/adbar/courlan

LICENSE=	APACHE20
LICENSE_FILE=	${WRKSRC}/LICENSE

BUILD_DEPENDS=	${PYTHON_PKGNAMEPREFIX}setuptools>=0:devel/py-setuptools@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}wheel>=0:devel/py-wheel@${PY_FLAVOR}
RUN_DEPENDS=	${PYTHON_PKGNAMEPREFIX}urllib3>=2.8.0,1<3,1:net/py-urllib3@${PY_FLAVOR}

USES=		python
USE_PYTHON=	autoplist concurrent pep517

NO_ARCH=	yes

# XXX: drop once devel/py-setuptools >= 77 (PEP 639 license fields)
post-patch:
	@${REINPLACE_CMD} -e 's|"setuptools>=77.0"|"setuptools"|' \
		-e 's|^license = \(".*"\)|license = { text = \1 }|' \
		${WRKSRC}/pyproject.toml

.include <bsd.port.mk>
