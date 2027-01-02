PORTNAME=	paida
PORTVERSION=	3.2.1.2.10
PORTREVISION=	3
CATEGORIES=	science python
MASTER_SITES=	SF/${PORTNAME}/${PORTNAME}/${PORTNAME}-3.2.1_2.10.1
PKGNAMEPREFIX=	${PYTHON_PKGNAMEPREFIX}
DISTNAME=	${PORTNAME}-3.2.1_2.10.1

BUILD_DEPENDS=	${PYTHON_PKGNAMEPREFIX}tkinter>0:x11-toolkits/py-tkinter@${PY_FLAVOR}

MAINTAINER=	ports@FreeBSD.org
COMMENT=	Pure Python scientific analysis package
WWW=		https://paida.sourceforge.net

DEPRECATED=	Python 2 code, fails to import on Python 3, dead upstream
EXPIRATION_DATE=2027-02-28

USES=		dos2unix python
USE_PYTHON=	distutils autoplist

.include <bsd.port.mk>
