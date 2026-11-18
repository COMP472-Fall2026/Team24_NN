from pathlib import Path

import duckdb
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


    def bronze(dbname="out/hello.duckdb", quiet=True):
        Path(dbname).unlink(missing_ok=True)

        with duckdb.connect(dbname) as con:
            con.execute(DB.macro)
            img_test = con.read_csv("./data/image_test.csv")
            img_train = con.read_csv("./data/image_train.csv")
            txt_test = con.read_csv("./data/sentiment_test.csv")
            txt_train = con.read_csv("./data/sentiment_train.csv")
            sample_sub = con.read_csv("./data/sample_submission.csv")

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



def main():
    DB.bronze()


if __name__ == "__main__":
    main()
