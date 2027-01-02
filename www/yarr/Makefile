PORTNAME=	yarr
DISTVERSIONPREFIX=	v
DISTVERSION=	3.0
CATEGORIES=	www

MAINTAINER=	decke@FreeBSD.org
COMMENT=	Yet another rss reader
WWW=		https://github.com/nkanaev/yarr

LICENSE=	MIT
LICENSE_FILE=	${WRKSRC}/license

USES=		go:modules

USE_GITHUB=	yes
GH_ACCOUNT=	nkanaev
GH_TUPLE=	\
		evanw:esbuild:v0.28.2:evanw_esbuild/vendor/github.com/evanw/esbuild \
		expr-lang:expr:v1.18.2:expr_lang_expr/vendor/github.com/expr-lang/expr \
		fyne-io:systray:v1.12.2:fyne_io_systray/vendor/fyne.io/systray \
		godbus:dbus:v5.1.0:godbus_dbus_v5/vendor/github.com/godbus/dbus/v5 \
		golang:net:v0.65.0:golang_net/vendor/golang.org/x/net \
		golang:sys:v0.51.0:golang_sys/vendor/golang.org/x/sys \
		golang:text:v0.45.0:golang_text/vendor/golang.org/x/text \
		lib:pq:v1.12.3:lib_pq/vendor/github.com/lib/pq \
		mattn:go-sqlite3:v1.14.55:mattn_go_sqlite3/vendor/github.com/mattn/go-sqlite3

USE_RC_SUBR=	${PORTNAME}

GO_TARGET=	./cmd/yarr/main.go:yarr
GO_BUILDFLAGS=	-tags "sqlite_foreign_keys release" -ldflags "-X main.Version=${PORTVERSION}"

PLIST_FILES=	bin/${PORTNAME}

.include <bsd.port.mk>
