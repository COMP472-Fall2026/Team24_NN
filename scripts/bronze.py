from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

# todo: develop this


class DB:
    macro = r"""
    create macro scan(x) as table
    select
        unnest([*columns('.*_alias')]) as col_name,
        unnest([*columns('.*_distinct')]) as col_distinct,
        unnest([*columns('.*_type')]) as col_type,
        unnest([*columns('.*_count')]) as col_count,
        unnest([*columns('.*_null')]) as col_null,
        -- unnest([*columns('.*_list')]) as col_list,
        unnest([*columns('.*_unique')]) as col_unique,
        unnest([*columns('.*_int')]) as col_int,
        unnest([*columns('.*_double')]) as col_double,
        col_double - col_int as strictly_double,
        (select count(*) from (select distinct * from query_table(x))) as table_distinct_rows,
        (select count(*) from query_table(x)) as table_rows
    from (
        select
            any_value(alias(columns(*))) as "\0_alias",
            any_value(typeof(columns(*))) as "\0_type",
            sum(
                (try_cast(columns(*) as double)::varchar)
                == (try_cast(columns(*) as double)::varchar)
            ) as "\0_double",
            sum(
                (try_cast(columns(*) as integer)::double::varchar)
                == (try_cast(columns(*) as double)::varchar)
            ) as "\0_int",
            count(columns(*)) as "\0_count",
            countif(columns(*) is not distinct from null) as "\0_null",
            list_sort(list(columns(*)::varchar)) as "\0_list",
            list_distinct(list(columns(*)::varchar)) as "\0_unique",
            count(distinct columns(*)) as "\0_distinct"
        from query_table(x)
    );
    """

    @staticmethod
    def con():
        fp = Path("out/hello.duckdb")
        return duckdb.connect(fp)

    @staticmethod
    def bronze(dbname="out/hello.duckdb", quiet=True):
        Path(dbname).unlink(missing_ok=True)
        datapath = Path("./data")

        with duckdb.connect(Path(dbname)) as con:
            con.execute(DB.macro)
            img_test = con.read_csv(datapath / "image_test.csv")
            img_train = con.read_csv(datapath / "image_train.csv")
            txt_test = con.read_csv(datapath / "sentiment_test.csv")
            txt_train = con.read_csv(datapath / "sentiment_train.csv")
            sample_sub = con.read_csv(datapath / "sample_submission.csv")

            img_test.to_table("img_test")
            img_train.to_table("img_train")
            txt_test.to_table("txt_test")
            txt_train.to_table("txt_train")
            sample_sub.to_table("sample_submission")

            # con.execute("export database '.' (format csv)")

            if quiet:
                return

            con.sql("""show tables""").show()
            tables = [img_test, img_train, txt_test, txt_train, sample_sub]
            for t in tables:
                print(t.limit(3).df())

            for (t,) in con.sql("show tables").fetchall():
                s = con.sql(f"from scan({t})")
                print(s.df())

            txt_id_cols = set(txt_train.columns) & set(txt_test.columns) & set(sample_sub.columns)
            txt_target_cols = set(txt_train.columns) - set(txt_test.columns)
            txt_feature_cols = set(txt_train.columns) - set(txt_id_cols) - set(txt_target_cols)
            print(txt_id_cols, txt_target_cols, txt_feature_cols)

            img_id_cols = set(img_train.columns) & set(img_test.columns) & set(sample_sub.columns)
            img_target_cols = set(img_train.columns) - set(img_test.columns)
            img_feature_cols = set(img_train.columns) - set(img_id_cols) - set(img_target_cols)
            print(img_id_cols, img_target_cols, img_feature_cols)

    @staticmethod
    def egress():
        with DB.con() as con:
            txt_sub = con.sql("from txt_y_test")
            img_sub = con.sql("from img_y_test")

            sub = txt_sub.union(img_sub)
            outpath = Path("./out")
            sub.to_table("submission")
            con.execute(f"export database '{outpath}' (format csv)")

            sub.show()

    # ingress would look something like this:
    @staticmethod
    def get_numpy_txt_task():

        with DB.con() as con:
            X_tr = np.stack(
                list(
                    con.sql("select columns('feature_*')::float from txt_train")
                    .fetchnumpy()
                    .values()
                ),
                axis=1,
            )
            y_tr = con.sql("select label from txt_train").fetchnumpy()["label"]
            X_te = np.stack(
                list(
                    con.sql("select columns('feature_*')::float from txt_test")
                    .fetchnumpy()
                    .values()
                ),
                axis=1,
            )
            ids = con.sql("select id from txt_test").df()["id"]
        return X_tr, y_tr, X_te, ids

    @staticmethod
    def get_numpy_img_task():

        with DB.con() as con:
            X_tr = np.stack(
                list(
                    con.sql("select columns('feature_*')::float from img_train")
                    .fetchnumpy()
                    .values()
                ),
                axis=1,
            )
            y_tr = con.sql("select label from img_train").fetchnumpy()["label"]
            X_te = np.stack(
                list(
                    con.sql("select columns('feature_*')::float from img_test")
                    .fetchnumpy()
                    .values()
                ),
                axis=1,
            )
            ids = con.sql("select id from img_test").df()["id"]
        return X_tr, y_tr, X_te, ids


# todo: egress


def txt_task():
    (
        X_tr,
        y_tr,
        X_te,
        ids,
    ) = DB.get_numpy_txt_task()
    from models import ClassifierFactory
    from sklearn.model_selection import GridSearchCV

    factory = ClassifierFactory()
    search = GridSearchCV(
        factory.build_pipeline(),
        factory.param_grid(),
        cv=5,
    )

    # outer = GridSearchCV(
    #     search,
    #     {},
    #     cv=5,
    # )
    search.fit(X_tr, y_tr)

    y_te = search.predict(X_te)

    df_sub = pd.DataFrame({"id": ids, "label": y_te})
    print(df_sub)
    with DB.con() as con:
        con.sql("from df_sub").to_table("txt_y_test")

    print(y_te)


def img_task():
    (
        X_tr,
        y_tr,
        X_te,
        ids,
    ) = DB.get_numpy_img_task()
    from models import ClassifierFactory
    from sklearn.model_selection import GridSearchCV

    factory = ClassifierFactory()
    search = GridSearchCV(
        factory.build_pipeline(),
        factory.param_grid(),
        cv=5,
        verbose=10,
        n_jobs=2,
    )

    # outer = GridSearchCV(
    #     search,
    #     {},
    #     cv=5,
    # )
    search.fit(X_tr, y_tr)

    y_te = search.predict(X_te)

    df_sub = pd.DataFrame({"id": ids, "label": y_te})
    print(df_sub)
    with DB.con() as con:
        con.sql("from df_sub").to_table("img_y_test")

    print(y_te)


def main():
    DB.bronze()

    print(DB.get_numpy_img_task())
    print(DB.get_numpy_txt_task())
    txt_task()
    img_task()
    DB.egress()


if __name__ == "__main__":
    main()
