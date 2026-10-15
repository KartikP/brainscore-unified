// Reconstruct trajectories with the unmodified, pinned experiment physics code.
// This runs physics only; it does not emulate a browser or participant input.
const fs = require('fs');
const path = require('path');
const vm = require('vm');
const [source, task, snapshot, special, special2] = process.argv.slice(2);
const base = path.join(source, 'code/experiments', task);
const read = name => fs.readFileSync(path.join(base, name), 'utf8');
const context = vm.createContext({window: {devicePixelRatio: 1}, console: {log() {}}});
vm.runInContext(read('static/lib/Box2dWeb-2.1.a.3.js'), context);
context.require = name => {
    if (name === 'box2dweb') return context.Box2D;
    if (name === 'jsonfile') return {};
    throw new Error('Unexpected physics dependency: ' + name);
};
context.module = {exports: {}};
const still = snapshot.startsWith('trial:');
context.data = JSON.parse(read(still ? 'static/stimuli/' + snapshot.slice(6) + '.json' :
    'static/images/stimuli/snapshot_' + snapshot + '.json'));
const modern = task.startsWith('exp3');
const engine = modern ? 'brick_world.js' : task.startsWith('exp2') ? 'brick_engine.js' :
    task.endsWith('selection') ? 'brick_interface_exp.js' : 'counterfactual_brick.js';
vm.runInContext(read('static/lib/' + engine), context);
const trajectory = vm.runInContext(`
    var frames = [];
    function capture(bricks) {
        return bricks.map((b, i) => ({x: b.GetPosition().x, y: b.GetPosition().y,
                                 angle: b.GetAngle(), image: i === ${Number(special ?? -1)} ?
                                 'brick_special.png' : i === ${Number(special2 ?? -1)} ?
                                 'brick_white.png' : 'brick.png'}));
    }
    if (${modern}) {
        var physics = new BrickWorld(false);
        physics.loadData(data, ${Number(special ?? -1)}, ${Number(special2 ?? -1)});
        if (${still}) {
            frames.push(capture(physics.bricks_array));
        } else {
        // loadClip's 800 ms delay, then removeBrick(0, 0, -1): the released
        // implementation resolves -1 to brick 0, despite all bricks being red.
        for (var j = 0; j < 48; j++) frames.push(capture(physics.bricks_array));
        physics.removeBrick(0, 0, -1);
        var quiet = 0;
        for (var j = 1; j < animate_time && quiet <= 10; j++) {
            var velocity = physics.bricks_array.reduce((s, b) =>
                [s[0] + b.GetLinearVelocity().Length(),
                 s[1] + Math.abs(b.GetAngularVelocity())], [0, 0]);
            if (velocity[0] < 0.1 && velocity[1] < 0.1) quiet++;
            physics.world.Step(1 / 60, 5, 5);
            physics.world.ClearForces();
            physics.destroyDeadBricks();
            frames.push(capture(physics.bricks_array));
        }
        }
    } else {
        visualize = false;
        high = true;
        loadingData = true;
        loading_data = true;
        brick_positions_loaded = data;
        setupWorld();
        generateBrickPositions();
        frames.push(capture(bricks_array));
        for (var j = 1; j < high_time; j++) {
            world.Step(1 / 60, 5, 5);
            world.ClearForces();
            // The original draws this frame before removing fallen bricks.
            frames.push(capture(bricks_array));
            removeDeadBricks();
        }
    }
    ({fps: 60, frames: frames});
`, context);
process.stdout.write(JSON.stringify(trajectory));
