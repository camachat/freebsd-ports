PORTNAME=	passlib
PORTVERSION=	1.10.0
PORTREVISION=	1
CATEGORIES=	security python
MASTER_SITES=	PYPI
PKGNAMEPREFIX=	${PYTHON_PKGNAMEPREFIX}

MAINTAINER=	joneum@FreeBSD.org
COMMENT=	Comprehensive password hashing framework supporting over 30 schemes
WWW=		https://passlib.readthedocs.io/

LICENSE=	BSD3CLAUSE
LICENSE_FILE=	${WRKSRC}/LICENSE

BUILD_DEPENDS=	${PYTHON_PKGNAMEPREFIX}hatchling>=0:devel/py-hatchling@${PY_FLAVOR}
TEST_DEPENDS=	${PYTHON_PKGNAMEPREFIX}argon2-cffi>=18.2.0:security/py-argon2-cffi@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}bcrypt>=3.1.0:security/py-bcrypt@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}cryptography>=43.0.1:security/py-cryptography@${PY_FLAVOR}

USES=		python
USE_PYTHON=	autoplist pep517 pytest

NO_ARCH=	yes

OPTIONS_DEFINE=		ARGON2 BCRYPT TOTP
OPTIONS_DEFAULT=	BCRYPT

ARGON2_DESC=	Argon2 hash support
BCRYPT_DESC=	BCrypt hash support
TOTP_DESC=	Encryption of stored TOTP keys

ARGON2_RUN_DEPENDS=	${PYTHON_PKGNAMEPREFIX}argon2-cffi>=18.2.0:security/py-argon2-cffi@${PY_FLAVOR}
BCRYPT_RUN_DEPENDS=	${PYTHON_PKGNAMEPREFIX}bcrypt>=3.1.0:security/py-bcrypt@${PY_FLAVOR}
TOTP_RUN_DEPENDS=	${PYTHON_PKGNAMEPREFIX}cryptography>=43.0.1:security/py-cryptography@${PY_FLAVOR}

.include <bsd.port.mk>
