/* Looping research clips (home page and research theme windows).
   The clips are silent, load only when they come on screen, and stop
   when they leave it. Each has its own pause button, and nothing plays
   by itself when the visitor has asked for reduced motion. Without
   JavaScript the browser's own video controls are shown instead. */
(function () {
    'use strict';

    var CLIPS = [
        {
            id: 'dual-drone-juggling',
            label: 'Cooperative 3D pole bounce-toss & vertical catch across two Crazyflie quadrotors (125 Hz stereo vision)',
            alt: '3D 1 kHz MuJoCo multi-body contact simulation of two 31-gram Crazyflie 2.1 brushless quadrotors inside a closed flight lab performing four continuous back-and-forth vertical pole bounce-tosses, DShot-3D in-place recoil stops, and compliant telescopic spring-cup vertical catches using only 125 Hz delayed noisy stereo camera measurements.',
            wide: true
        },
        {
            id: 'crazyflie-kcd',
            label: 'Nano-quadrotor gate slalom under random radio delays',
            alt: '3D physics simulation of a 29-gram Bitcraze Crazyflie 2.1+ nano-quadrotor flying a figure-eight slalom through four narrow gates under switching radio delays and wind gusts. The blue quadrotor inside an adaptive 3D conformal wireframe safety cage clears every gate, while a red constrained nominal MPC baseline clips the gates.',
            light: true
        },
        {
            id: 'go2-parkour-kcd',
            label: 'Unitree Go2 3D parkour under network and perception delays',
            alt: '3D 1 kHz multi-contact simulation of a 15-kilogram Unitree Go2 quadruped climbing stairs, vaulting a bridge hurdle, crossing a wet slab, descending stairs and hopping off a block under 0 to 150 ms delays. The blue Go2 with online label-free conformal tread and takeoff tightening finishes cleanly, while a red constrained nominal MPC baseline collides at the bridge hurdle.',
            light: true
        },
        {
            id: 'aerial-navigation',
            label: 'Quadrotor in an unmapped warehouse',
            alt: 'Simulation of a quadrotor flying past storage racks in a warehouse to reach a goal point.'
        },
        {
            id: 'quadruped-locomotion',
            label: 'Quadruped on logs and ice',
            alt: 'Simulation of a four-legged robot walking a course of pylons, logs and ice. A blue robot completes the course while a red robot falls.',
            light: true
        },
        {
            id: 'humanoid-locomotion',
            label: 'Humanoid on planks and wet ground',
            alt: 'Simulation of a humanoid robot walking a course of pylons, planks and wet ground. A blue robot completes the course while a red robot falls.',
            light: true
        }
    ];

    var ICON_PAUSE = '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/></svg>';
    var ICON_PLAY = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5.2v13.6a.7.7 0 0 0 1.07.6l10.6-6.8a.7.7 0 0 0 0-1.2L9.07 4.6A.7.7 0 0 0 8 5.2z"/></svg>';

    var reduceMotion = !!(window.matchMedia &&
        window.matchMedia('(prefers-reduced-motion: reduce)').matches);

    var observer = null;
    if ('IntersectionObserver' in window) {
        observer = new IntersectionObserver(function (entries) {
            entries.forEach(function (entry) {
                var video = entry.target;
                if (!entry.isIntersecting) {
                    video.pause();
                } else if (!video._stopped) {
                    start(video);
                }
            });
        }, { threshold: 0.3 });
    }

    function start(video) {
        var attempt = video.play();
        // If the browser refuses to autoplay, the still image and the play button remain
        if (attempt && attempt.catch) attempt.catch(function () {});
    }

    function syncButton(video) {
        var button = video._button;
        if (!button) return;
        button.innerHTML = video.paused ? ICON_PLAY : ICON_PAUSE;
        button.setAttribute('aria-label', (video.paused ? 'Play' : 'Pause') + ' animation: ' + video._label);
    }

    function setUp(video) {
        if (video._ready) return;
        video._ready = true;
        video._label = video.getAttribute('data-label') || 'research clip';
        // Stopped means the visitor chose not to watch; scrolling does not restart it
        video._stopped = reduceMotion;

        video.muted = true;
        video.removeAttribute('controls');

        var button = document.createElement('button');
        button.type = 'button';
        button.className = 'demo-toggle';
        video._button = button;
        video.parentNode.appendChild(button);

        function toggle() {
            if (video.paused) {
                video._stopped = false;
                start(video);
            } else {
                video._stopped = true;
                video.pause();
            }
        }

        button.addEventListener('click', toggle);
        video.addEventListener('click', toggle);
        video.addEventListener('play', function () { syncButton(video); });
        video.addEventListener('pause', function () { syncButton(video); });
        syncButton(video);

        if (observer) {
            observer.observe(video);
        } else if (!video._stopped) {
            start(video);
        }
    }

    function each(root, fn) {
        var videos = (root || document).querySelectorAll('video.demo-video');
        Array.prototype.forEach.call(videos, fn);
    }

    function init(root) {
        each(root, setUp);
    }

    // Stop the clips inside root and stop watching them, for example when the
    // window holding them is closed or its content is about to be replaced
    function release(root) {
        each(root, function (video) {
            video.pause();
            if (observer) observer.unobserve(video);
        });
    }

    // Markup for one clip, for pages that build their content in JavaScript
    function html(clip) {
        var base = 'media/' + clip.id;
        var mediaClass = 'demo-media' + (clip.light ? ' demo-media-light' : '') + (clip.wide ? ' demo-media-wide' : '');
        var dims = clip.wide ? ' width="1280" height="720"' : ' width="800" height="600"';
        return '<div class="' + mediaClass + '">' +
            '<video class="demo-video" muted loop playsinline controls preload="none"' +
            dims + ' poster="' + base + '.jpg"' +
            ' data-label="' + clip.label + '" aria-label="' + clip.alt + '">' +
            '<source src="' + base + '.mp4" type="video/mp4">' +
            '</video>' +
            '<span class="demo-tag">Simulation</span>' +
            '</div>';
    }

    window.Demos = {
        clips: CLIPS,
        html: html,
        init: init,
        release: release
    };

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', function () { init(document); });
    } else {
        init(document);
    }
})();
