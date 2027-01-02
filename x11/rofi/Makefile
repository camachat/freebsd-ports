PORTNAME=	rofi
DISTVERSION=	2.1.2
CATEGORIES=	x11 ${EXTRA_CATEGORIES}

MAINTAINER=	nomoo@nomoo.ru
COMMENT=	Window switcher, run dialog and dmenu replacement
WWW=		https://github.com/davatorium/rofi

LICENSE=	MIT
LICENSE_FILE=	${WRKSRC}/COPYING

LIB_DEPENDS=	libstartup-notification-1.so:x11/startup-notification \
		libxcb-cursor.so:x11/xcb-util-cursor \
		libxcb-ewmh.so:x11/xcb-util-wm \
		libxcb-icccm.so:x11/xcb-util-wm \
		libxcb-keysyms.so:x11/xcb-util-keysyms \
		libxcb-util.so:x11/xcb-util \
		libxcb-xrm.so:x11/xcb-util-xrm \
		libxkbcommon-x11.so:x11/libxkbcommon
RUN_DEPENDS=	gsed:textproc/gsed

USES=		bison gnome meson pkgconfig shebangfix
USE_GITHUB=	yes
GH_ACCOUNT=	davatorium
GH_TUPLE=	sardemff7:libgwater:d86f9903efb9c490c0e3b0316d7f2da5b5a5632c:libgwater/subprojects/libgwater \
		sardemff7:libnkutils:d436ee7a35eae0a6f926f375727bb3f99bc285f4:libnkutils/subprojects/libnkutils
USE_GNOME=	cairo gdkpixbuf librsvg2 pango
SHEBANG_FILES=	script/get_git_rev.sh script/rofi-sensible-terminal
bash_CMD=	${SH}

OPTIONS_DEFINE=		MANPAGES MPD TEST WAYLAND X11
OPTIONS_DEFAULT=	MANPAGES WAYLAND X11
OPTIONS_SUB=		yes

MPD_DESC=	Music Player Daemon protocol support

MANPAGES_BUILD_DEPENDS=	pandoc:textproc/hs-pandoc
MPD_LIB_DEPENDS=	libmpdclient.so:audio/libmpdclient
TEST_BUILD_DEPENDS=	checkmk:devel/check
TEST_MESON_ENABLED=	check
WAYLAND_BUILD_DEPENDS=	wayland-protocols>0:graphics/wayland-protocols
WAYLAND_LIB_DEPENDS=	libwayland-client.so:graphics/wayland
WAYLAND_RUN_DEPENDS=	wayland-protocols>0:graphics/wayland-protocols
WAYLAND_MESON_ENABLED=	wayland
X11_USES=		xorg
X11_USE=		XORG=xcb
X11_MESON_ENABLED=	xcb

.include <bsd.port.mk>
