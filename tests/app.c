#include "maps.h"
#include <criterion/criterion.h>
#include <stdlib.h>

Test(catalog, rejects_unsafe_filenames) {
    cr_assert(valid_id("DS0123-4567AB001"));
    cr_assert_not(valid_id("../other"));
    cr_assert_not(valid_id("abc"));
    cr_assert_not(valid_id("AAA/BBB"));
}

Test(map, publishes_only_a_complete_scan) {
    app.nfilms = 1;
    app.nplaces = 1;
    app.film = allocate(1, sizeof(Film));
    app.place = allocate(1, sizeof(Place));
    cr_assert(copy_text(app.place[0].id, sizeof app.place[0].id, "UA00000000000000000"));
    Map *m = allocate(1, sizeof(Map));
    m->cells = 12;
    m->nplaces = 1;
    m->places = allocate(1, sizeof(Location));
    m->places[0] = (Location){0, 1};
    for (int i = 0; i < 6; i++)
        m->checks[i] = (Scores){.cells = 12, .image_count = 75, .road_count = 50};
    m->checks[5].cells--;
    cr_assert_not(publish(app.film, m));
    cr_assert_eq(atomic_load(&app.published), 0);
    cr_assert_null(atomic_load(&app.film->map));
    m->checks[5].cells++;
    cr_assert(publish(app.film, m));
    cr_assert_not(publish(app.film, m));
    Json *state = activity();
    cr_assert_eq(json_object_get_int(get(state, "published")), 1);
    cr_assert_eq(json_object_get_int(get(state, "settlements")), 1);
    json_object_put(state);
    clear_catalog();
}
