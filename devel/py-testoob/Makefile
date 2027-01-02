PORTNAME=	testoob
PORTVERSION=	1.15
PORTREVISION=	4
CATEGORIES=	devel python
MASTER_SITES=	SF \
		PYPI
PKGNAMEPREFIX=	${PYTHON_PKGNAMEPREFIX}

MAINTAINER=	ports@FreeBSD.org
COMMENT=	Advanced unit testing framework for PyUnit
WWW=		https://github.com/testoob/testoob

LICENSE=	APACHE20
LICENSE_FILE=	${WRKSRC}/docs/LICENSE-2.0.txt

DEPRECATED=	Python 2 code, fails to import on Python 3, dead upstream
EXPIRATION_DATE=2027-02-28

OPTIONS_DEFINE=	TWISTED
TWISTED_DESC=	enable running in threads

NO_ARCH=	yes
USES=		dos2unix python tar:bzip2
USE_PYTHON=	autoplist distutils

TWISTED_RUN_DEPENDS=	${PYTHON_PKGNAMEPREFIX}twisted>=0:devel/py-twisted@${PY_FLAVOR}

.include <bsd.port.mk>
